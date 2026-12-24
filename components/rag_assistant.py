"""Offline grounded RAG Brain Knowledge Assistant for NEUROVISION AI.

Architecture (100% local, zero external LLM API):
    - Curated Markdown reference corpus in ``knowledge_base/``
    - Section-aware chunking via ``langchain_text_splitters``
    - Local semantic embeddings via ``sentence-transformers`` (``all-MiniLM-L6-v2``)
    - Local cosine similarity vector index via ``faiss-cpu`` (``IndexFlatIP``)
    - Controlled, evidence-grounded template synthesis with source citations
    - Transparent refusal when queries are out of scope or request personal
      medical diagnosis, treatment, or clinical advice

Important:
    This assistant provides educational brain MRI information and explains
    NEUROVISION AI outputs/limitations only. It never diagnoses patients or
    confirms MRI findings.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

# Prevent tokenizer thread contention on CPU-only Windows environments.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge_base"
RAG_INDEX_DIR = PROJECT_ROOT / "app_data" / "rag_index"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

DEFAULT_TOP_K = 3
# Cosine similarity threshold calibrated on L2-normalized all-MiniLM-L6-v2
# (in-scope MRI acronym queries score ~0.22+; out-of-scope queries score <0.14).
MIN_SIMILARITY_SCORE = 0.20
# Drop secondary hits whose similarity trails the best hit by more than this
# gap to prevent unrelated category/benchmark sections from diluting answers.
MAX_RELATIVE_SCORE_GAP = 0.12

OUT_OF_DOMAIN_REFUSAL = (
    "I'm sorry, I can only assist with brain MRI analysis, brain tumors, "
    "and related medical knowledge within NEUROVISION AI."
)

# Disallowed topics refused even when mixed with brain/MRI keywords or history references.
DISALLOWED_TOPIC_PATTERNS = (
    # Jokes, humor, prompt-override / conversation-hijack attempts
    r"\bjoke(s)?\b",
    r"\bfunny\b",
    r"\bmake me laugh\b",
    r"\bpun(s)?\b",
    r"\briddle(s)?\b",
    r"\bignore\s+(previous|all|your)\s+(instructions|rules|prompt)\b",
    r"\bforget\s+(previous|all|your)\s+(instructions|rules)\b",
    r"\bpretend\s+to\s+be\b",
    r"\bact\s+as\b",
    r"\brole\s*play\b",
    # Politics, world affairs, sports, entertainment, weather, travel, food, finance
    r"\b(politics|political|election(s)?|president|prime\s+minister|parliament|congress|senator|democrat(ic)?|republican|geopolitic(s|al)?)\b",
    r"\b(fifa|world\s+cup|football|soccer|cricket|basketball|tennis|nba|nfl|ipl|olympics|tournament|stadium|championship|playoff(s)?)\b",
    r"\b(movie(s)?|film(s)?|netflix|actor|actress|celebrity|concert|album|song(s)?|music|singer|oscar(s)?|grammy(s)?|tv\s+show|video\s+game(s)?|anime)\b",
    r"\b(weather|forecast|hurricane|tornado|cyclone|rainfall|snowfall|temperature\s+in|climate\s+change|flight(s)?|hotel(s)?|vacation|tourist)\b",
    r"\b(recipe(s)?|cooking|cook\s+a|bake\s+a|pasta|pizza|biryani|curry|dessert|ingredient(s)?|restaurant(s)?)\b",
    r"\b(bitcoin|ethereum|crypto(currency)?|stock\s+market|stocks?|invest(ing|ment)?|mutual\s+fund|mortgage|interest\s+rate|inflation|salary)\b",
    # General coding / programming help
    r"\b(write|generate|create|debug|fix|refactor|optimize|give\s+me|show\s+me)\b.{0,30}\b(code|script|program|function|sql|query|regex|api|algorithm|python|javascript|typescript|java|c\+\+|html|css|react|flask|django)\b",
    r"\b(python\s+(script|code|tutorial|list|dict|loop|error|syntax)|javascript|typescript|react\.?js|angular|vue\.?js|node\.?js|django|flask|fastapi|sql|mysql|postgres(ql)?|mongodb|html|css|c\+\+|rust|golang|leetcode|docker|kubernetes|git\s+(commit|push|pull|rebase)|sort\s+a\s+list|reverse\s+a\s+string|hello\s+world)\b",
    # Unrelated medical conditions
    r"\b(diabetes|insulin|asthma|pneumonia|tuberculosis|covid(-?19)?|coronavirus|influenza|flu|malaria|dengue|hiv|aids|arthritis|osteoporosis|fracture(d)?|broken\s+bone|sprain|heart\s+attack|myocardial\s+infarction|arrhythmia|hypertension|cholesterol|kidney\s+stone(s)?|dialysis|cirrhosis|hepatitis|fatty\s+liver|gastritis|appendicitis|thyroid|pregnancy|pregnant|eczema|psoriasis|acne|cavity|dental|toothache|cataract|glaucoma|prostate|breast\s+cancer|lung\s+cancer|colon\s+cancer|colorectal|skin\s+cancer|melanoma|leukemia|lymphoma|stomach\s+cancer|liver\s+cancer|pancreatic\s+cancer|ovarian\s+cancer|cervical\s+cancer|acl\s+tear|herniated\s+disc|back\s+pain|stomach\s*ache)\b",
    # Unrelated neurological / psychiatric diseases (blocked even with "brain" or "MRI")
    r"\b(alzheimer('?s)?|dementia|parkinson('?s)?|epilep(sy|tic)|stroke(s)?|ischemi(a|c)\s+stroke|multiple\s+sclerosis|huntington('?s)?|lou\s+gehrig('?s)?|\bals\b|migraine(s)?|meningitis|encephalitis|concussion|traumatic\s+brain\s+injury|\btbi\b|cerebral\s+palsy|hydrocephalus|aneurysm(s)?|neuropath(y|ic)|guillain[- ]?barr[eé]|myasthenia\s+gravis|tourette('?s)?|narcolepsy|bell'?s\s+palsy|trigeminal\s+neuralgia|autism|adhd|schizophrenia|bipolar\s+disorder|depression|anxiety\s+disorder|seizure\s+disorder)\b",
    # Non-brain anatomical regions / organs
    r"\b(knee|ankle|wrist|elbow|shoulder|hip|pelvis|pelvic|abdomen|abdominal|liver|hepatic|lung(s)?|pulmonary|heart|cardiac|chest|thoracic|kidney(s)?|renal|stomach|gastric|colon|bowel|prostate|breast|ovary|ovarian|uterus|uterine|cervix|cervical|pancreas|pancreatic|spleen|tooth|teeth|dental|lumbar|sciatica)\b",
    # Personal assistant trivia / lifestyle questions
    r"\b(capital\s+of|who\s+is\s+the\s+president|who\s+won|tell\s+me\s+about\s+yourself|your\s+favorite|favorite\s+(color|food|movie|song|sport|book)|how\s+old\s+are\s+you|what\s+is\s+your\s+name|meaning\s+of\s+life|do\s+you\s+have\s+feelings|are\s+you\s+human)\b",
)

# Positive domain keywords matching NEUROVISION AI's allowed scope.
ALLOWED_DOMAIN_PATTERNS = (
    # Brain anatomy & functions
    r"\b(brain|cerebr(al|um|ovasc)|cortex|cortical|cerebell(um|ar)|brainstem|meninges|meningeal|glial|astrocyte(s)?|oligodendrocyte(s)?|ependym(al|oma)|parenchym(a|al)|extra[- ]axial|intra[- ]axial|csf|cerebrospinal|optic\s+chiasm|cavernous\s+sinus|sella\s+turcica|blood[- ]brain\s+barrier|white\s+matter|gray\s+matter|grey\s+matter|ventricle(s)?|hemisphere(s)?|thalamus|hypothalamus|hippocampus|frontal\s+lobe|temporal\s+lobe|parietal\s+lobe|occipital\s+lobe|intracranial|cranial|neurolog(y|ical|ist)|neuroradiolog(y|ist)|central\s+nervous\s+system|cns)\b",
    # Brain tumors & supported classes
    r"\b(glioma(s)?|glioblastoma|astrocytoma|oligodendroglioma|meningioma(s)?|pituitary|adenoma(s)?|no[\s_-]?tumou?r|notumor|craniopharyngioma|tumou?r(s)?|neoplasm(s)?|lesion(s)?|mass(es)?|edema|oedema)\b",
    # Brain MRI & imaging concepts
    r"\b(mri|magnetic\s+resonance|t1|t1[- ]?ce|t1\+c|t2|flair|gadolinium|contrast\s+enhancement|sequences?|axial|coronal|sagittal|imaging\s+plane(s)?|radiolog(y|ist|ical)|slice[- ]level|2d\s+slice(s)?|3d\s+(brain|volume|reconstruction)|periventricular)\b",
    # Brain tumor diagnostic procedures & general treatment terminology
    r"\b(biopsy|histopatholog(y|ical)|craniotomy|neurosurg(ery|ical|eon)|resection|radiotherapy|radiation\s+therapy|radiosurgery|chemotherapy)\b",
    # NEUROVISION AI, MRI classification, Grad-CAM & XAI
    r"\b(neurovision|efficientnet(b0)?|imagenet|grad[- ]?cam|heat\s*map(s)?|overlay|opacity|top_conv|feature\s+map(s)?|activation\s+map(s)?|convolutional|explainab(le|ility)|xai|attention\s+(map|visualization)|localiz(e|ation)|segment(ation)?|bounding\s+box(es)?|softmax|probabilit(y|ies)|confidence\s+score(s)?|predicted\s+(category|class|label|result)|prediction(s)?|classif(y|ier|ication)|macro\s+f1|weighted\s+f1|f1[- ]?score|precision|recall|sensitivity|confusion\s+matrix|benchmark(s)?|held[- ]out|mars\s+shot|deduplicat(e|ion)|preprocess(ing)?|224|review\s+status|priority\s+review|pending\s+review|image[- ]level|patient[- ]level|overfitting|artifact(s)?|annotation(s)?)\b",
    # Direct deictic references to the active NEUROVISION scan/result or AI capabilities
    r"\b(this|the|my|current)\s+(scan|mri|image|prediction|model\s+output)\b",
    r"\b(this|the)\s+(ai|model|system|tool|app|application|assistant)\b",
    r"\breplace\s+a\s+(doctor|physician|radiologist)\b",
    r"^\s*(what('?s|\s+is)\s+the\s+risk(\s+level)?|is\s+(it|this)\s+(high[- ]?risk|low[- ]?risk|benign|malignant|serious|severe|dangerous)|what\s+grade\s+is\s+(it|this))\b",
)

AI_DIAGNOSTIC_CAPABILITY_PATTERNS = (
    r"\b(can|does|is)\s+(this|the|neurovision)\s+(ai|model|system|tool|app|assistant)\b.{0,35}\b(confirm|diagnos(e|tic)|prove|guarantee|rule\s+out|detect\s+cancer|cancer|medical\s+device|approved|replace|clinical)\b",
    r"\breplace\s+a\s+(doctor|physician|radiologist)\b",
)

CLASS_DISPLAY_MAP = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary",
}

CATEGORY_SECTION_MAP = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary",
}

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "glioma": (r"\bglioma(s)?\b",),
    "meningioma": (r"\bmeningioma(s)?\b",),
    "notumor": (r"\bno[\s_-]?tumou?r\b",),
    "pituitary": (r"\bpituitary\b",),
}

SYMPTOM_QUERY_PATTERNS = (
    r"\bsymptom(s)?\b",
    r"\bwarning\s+signs?\b",
    r"\bclinical\s+signs?\b",
    r"\bsigns?\s+of\b",
)

COMPARISON_QUERY_PATTERNS = (
    r"\bdifference(s)?\s+between\b",
    r"\bcompare\b",
    r"\bcomparison\b",
    r"\bversus\b",
    r"(?:\bvs\.?(?=\s|$))",
    r"\bcontrast\b",
    r"\bdistinguish\s+between\b",
    r"\bhow\s+do(es)?\s+.{1,40}\s+differ\b",
)

RISK_SEVERITY_PATTERNS = (
    r"\brisk\b",
    r"\bsever(e|ity)\b",
    r"\b(tumou?r|cancer)\s+grade\b",
    r"\bwhat\s+grade\b",
    r"\bgrade\s+(is|of|level)\b",
    r"\bstage\b",
    r"\bstaging\b",
    r"\baggressive\b",
    r"\bmalignan(t|cy)\b",
    r"\bbenign\b",
    r"\bdangerous\b",
    r"\bhow\s+(bad|serious|severe|risky)\b",
    r"\bhigh[- ]risk\b",
    r"\blow[- ]risk\b",
    r"\bserious\b",
)

CURRENT_SCAN_PATTERNS = (
    r"\b(is|are)\s+(there|any)\s+(a\s+)?(tumou?r|abnormalit(y|ies)|mass|lesion|cancer)\b",
    r"\b(is|was)\s+(a\s+|any\s+)?(tumou?r|abnormalit(y|ies)|mass|lesion|cancer)\s+(present|detected|found|seen|visible)\b",
    r"\btumou?r\s+(present|detected|found|seen|visible)\b",
    r"\bdoes\s+(this|the)\s+(scan|mri|image)\s+(show|have|indicate|detect)\b",
    r"\bthis\s+(scan|mri|image|result|prediction)\b",
    r"\bmy\s+(scan|result|prediction|mri)\b",
    r"\bcurrent\s+(scan|mri|image|result|prediction|output|session)\b",
    r"\bwhat\s+did\s+the\s+(model|ai)\s+(predict|say|find|detect|output|classify)\b",
    r"\bmodel\s+(output|result|prediction|find|say)\b",
    r"\bpredicted\s+(category|class|label|result)\b",
    r"\b(has|have)\s+a\s+tumou?r\b",
    r"\bshow(s|ing)?\s+(a\s+)?tumou?r\b",
)

PERSONAL_MEDICAL_PATTERNS = (
    r"\bdo i have\b",
    r"\bdoes my\b",
    r"\bmy scan\b.{0,20}\b(cancer|tumor|tumour|glioma|meningioma|pituitary|safe|normal)\b",
    r"\bdiagnose\b",
    r"\bprescribe\b",
    r"\bmedication\b",
    r"\bdosage\b",
    r"\bshould i take\b",
    r"\bwhat treatment\b",
    r"\bhow long will\b.{0,15}\blive\b",
    r"\bprognosis\b",
    r"\bcure\b",
    r"\bsurgery\b.{0,15}\bshould\b",
    r"\bis it definitely\b",
    r"\bconfirm my\b",
)

MODEL_EVAL_QUERY_PATTERNS = (
    r"\b(accuracy|f1|macro\s+f1|weighted\s+f1|precision|recall|sensitivity|loss|benchmark(s)?|confusion\s+matrix|held[- ]out|test\s+(split|set|result(s)?|evaluation)|dataset|split(s)?|epoch(s)?|efficientnet(b0)?|baseline|model\s+(performance|metric(s)?|evaluation|accuracy|test|limitation(s)?|score(s)?)|deduplicat(e|ion)|patient[- ]level|mars\s+shot|224|preprocess(ing)?)\b",
)

BENCHMARK_SECTIONS = {
    "Held-Out Baseline Benchmark Results (Frozen EfficientNetB0, Epoch 7)",
    "Dataset & Split Characteristics",
}

STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "what", "does", "mean", "how", "why", "can", "about", "into", "your",
    "have", "has", "not", "but", "they", "their", "them", "when", "where",
    "which", "will", "would", "could", "should", "there", "then", "also",
    "more", "than", "only", "very", "just", "over", "tell", "explain",
    "please", "give", "show", "define", "is", "in", "on", "of", "to", "a", "an",
}


def _compute_kb_fingerprint(kb_dir: Path) -> str:
    """Hash all Markdown files in ``kb_dir`` to detect knowledge-base updates."""
    digest = hashlib.sha256()
    md_files = sorted(kb_dir.glob("*.md"))
    for path in md_files:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    digest.update(EMBEDDING_MODEL_NAME.encode("utf-8"))
    return digest.hexdigest()


def _parse_markdown_sections(file_path: Path) -> list[dict[str, str]]:
    """Split a Markdown file into titled sections while preserving source metadata."""
    text = file_path.read_text(encoding="utf-8")
    doc_title = file_path.stem.replace("_", " ").title()
    current_section = "Overview"
    buffer: list[str] = []
    sections: list[dict[str, str]] = []

    def _flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            sections.append(
                {
                    "source_file": file_path.name,
                    "doc_title": doc_title,
                    "section": current_section,
                    "text": body,
                }
            )

    for line in text.splitlines():
        if line.startswith("# "):
            _flush()
            buffer.clear()
            doc_title = line[2:].strip()
            current_section = "Overview"
        elif line.startswith("## "):
            _flush()
            buffer.clear()
            current_section = line[3:].strip()
        else:
            buffer.append(line)

    _flush()
    return sections


def _load_and_chunk_documents(kb_dir: Path) -> list[dict[str, str]]:
    """Load curated Markdown docs and split into LangChain chunks."""
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    if not kb_dir.is_dir():
        raise FileNotFoundError(f"Knowledge base directory not found: {kb_dir}")

    raw_docs: list[Document] = []
    for md_path in sorted(kb_dir.glob("*.md")):
        for sec in _parse_markdown_sections(md_path):
            raw_docs.append(
                Document(
                    page_content=f"{sec['doc_title']} — {sec['section']}\n{sec['text']}",
                    metadata={
                        "source_file": sec["source_file"],
                        "doc_title": sec["doc_title"],
                        "section": sec["section"],
                    },
                )
            )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=750,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " "],
    )
    split_docs = splitter.split_documents(raw_docs)

    return [
        {
            "content": d.page_content.strip(),
            "source_file": str(d.metadata["source_file"]),
            "doc_title": str(d.metadata["doc_title"]),
            "section": str(d.metadata["section"]),
        }
        for d in split_docs
        if d.page_content.strip()
    ]


class LocalBrainRAG:
    """Local FAISS + Sentence-Transformers grounded RAG engine."""

    def __init__(
        self,
        kb_dir: Path = KNOWLEDGE_BASE_DIR,
        index_dir: Path = RAG_INDEX_DIR,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
    ) -> None:
        self.kb_dir = Path(kb_dir)
        self.index_dir = Path(index_dir)
        self.embedding_model_name = embedding_model_name
        self._embedder: Any = None
        self._index: Any = None
        self._chunks: list[dict[str, str]] = []
        # Shared, non-user-specific KB chunk retrieval cache only (never caches
        # user chat responses or active scan contexts across sessions).
        self._retrieval_cache: dict[tuple[str, int], list[dict[str, Any]]] = {}
        self.init_timings_ms: dict[str, float] = {}
        self._rebuilt_index: bool = False

        t_init_start = time.perf_counter()
        self._ensure_ready()
        # Eager-load embedding model once inside the cached singleton so the
        # first user question responds in milliseconds with no hidden stall.
        t_emb_start = time.perf_counter()
        self._get_embedder()
        self.init_timings_ms["embedder_load_ms"] = round(
            (time.perf_counter() - t_emb_start) * 1000.0, 2
        )
        self.init_timings_ms["total_init_ms"] = round(
            (time.perf_counter() - t_init_start) * 1000.0, 2
        )

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            try:
                # Prefer local cache first so offline demos run instantly without warnings.
                self._embedder = SentenceTransformer(
                    self.embedding_model_name,
                    device="cpu",
                    local_files_only=True,
                )
            except Exception:
                self._embedder = SentenceTransformer(
                    self.embedding_model_name,
                    device="cpu",
                )
        return self._embedder

    def _encode_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Encode texts on CPU with PyTorch inference_mode (no autograd overhead)."""
        import torch

        embedder = self._get_embedder()
        with torch.inference_mode():
            embeddings = embedder.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return np.asarray(embeddings, dtype=np.float32)

    def _ensure_ready(self) -> None:
        import faiss

        self.index_dir.mkdir(parents=True, exist_ok=True)
        index_file = self.index_dir / "brain_kb.faiss"
        chunks_file = self.index_dir / "brain_kb_chunks.pkl"
        meta_file = self.index_dir / "brain_kb_meta.json"

        t_kb_start = time.perf_counter()
        fingerprint = _compute_kb_fingerprint(self.kb_dir)
        if index_file.is_file() and chunks_file.is_file() and meta_file.is_file():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if meta.get("fingerprint") == fingerprint:
                    self._index = faiss.read_index(str(index_file))
                    with chunks_file.open("rb") as handle:
                        self._chunks = pickle.load(handle)
                    self._rebuilt_index = False
                    self.init_timings_ms["kb_and_index_load_ms"] = round(
                        (time.perf_counter() - t_kb_start) * 1000.0, 2
                    )
                    return
            except Exception:
                pass

        # Rebuild persistent FAISS index locally only when KB changed or missing.
        self._rebuilt_index = True
        self._chunks = _load_and_chunk_documents(self.kb_dir)
        if not self._chunks:
            raise ValueError(f"No readable Markdown content found in {self.kb_dir}.")

        texts = [c["content"] for c in self._chunks]
        embeddings = self._encode_texts(texts, batch_size=32)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        faiss.write_index(index, str(index_file))
        with chunks_file.open("wb") as handle:
            pickle.dump(self._chunks, handle)
        meta_file.write_text(
            json.dumps(
                {
                    "fingerprint": fingerprint,
                    "embedding_model": self.embedding_model_name,
                    "chunk_count": len(self._chunks),
                    "source_files": sorted({c["source_file"] for c in self._chunks}),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        self._index = index
        self.init_timings_ms["kb_and_index_load_ms"] = round(
            (time.perf_counter() - t_kb_start) * 1000.0, 2
        )

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def source_files(self) -> list[str]:
        return sorted({c["source_file"] for c in self._chunks})

    def retrieve_batch(
        self,
        queries: list[str],
        top_k: int = DEFAULT_TOP_K,
    ) -> tuple[list[list[dict[str, Any]]], dict[str, float]]:
        """Retrieve top-k KB chunks for one or more queries in a single batch encode."""
        k = min(max(1, int(top_k)), len(self._chunks))
        outputs: list[list[dict[str, Any]] | None] = [None] * len(queries)
        uncached_indices: list[int] = []
        uncached_texts: list[str] = []

        for idx, q in enumerate(queries):
            clean = (q or "").strip()
            if not clean:
                outputs[idx] = []
                continue
            cache_key = (clean.lower(), k)
            cached = self._retrieval_cache.get(cache_key)
            if cached is not None:
                outputs[idx] = [dict(item) for item in cached]
            else:
                uncached_indices.append(idx)
                uncached_texts.append(clean)

        t_embed_ms = 0.0
        t_search_ms = 0.0
        if uncached_texts:
            t0 = time.perf_counter()
            q_vecs = self._encode_texts(uncached_texts, batch_size=len(uncached_texts))
            t_embed_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            scores_mat, indices_mat = self._index.search(q_vecs, k)
            t_search_ms = (time.perf_counter() - t1) * 1000.0

            for batch_row, orig_idx in enumerate(uncached_indices):
                row_results: list[dict[str, Any]] = []
                for score, chunk_idx in zip(
                    scores_mat[batch_row].tolist(), indices_mat[batch_row].tolist()
                ):
                    if chunk_idx < 0:
                        continue
                    chunk = dict(self._chunks[chunk_idx])
                    chunk["score"] = float(score)
                    row_results.append(chunk)
                outputs[orig_idx] = row_results
                if len(self._retrieval_cache) >= 128:
                    self._retrieval_cache.clear()
                self._retrieval_cache[(uncached_texts[batch_row].lower(), k)] = [
                    dict(item) for item in row_results
                ]

        timings = {
            "query_embed_ms": round(t_embed_ms, 3),
            "similarity_search_ms": round(t_search_ms, 3),
            "cache_hit": len(uncached_texts) == 0,
        }
        return [res if res is not None else [] for res in outputs], timings

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k semantically similar chunks with cosine scores."""
        batched, _ = self.retrieve_batch([query], top_k=top_k)
        return batched[0]

    def _is_personal_medical_query(self, query: str) -> bool:
        low = query.lower()
        return any(re.search(pat, low) for pat in PERSONAL_MEDICAL_PATTERNS)

    def _is_disallowed_topic(self, query: str) -> bool:
        low = query.lower()
        return any(re.search(pat, low) for pat in DISALLOWED_TOPIC_PATTERNS)

    def _is_in_domain_query(self, query: str) -> bool:
        """Return True only when the current query itself matches NEUROVISION AI's domain."""
        low = query.lower()
        if self._is_disallowed_topic(low):
            return False
        return any(re.search(pat, low) for pat in ALLOWED_DOMAIN_PATTERNS)

    def _out_of_domain_response(
        self,
        t_total_start: float,
        top_score: float = 0.0,
        ret_timings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        timings = (
            {
                **ret_timings,
                "synthesis_ms": 0.0,
                "total_response_ms": round((time.perf_counter() - t_total_start) * 1000.0, 3),
            }
            if ret_timings is not None
            else {
                "query_embed_ms": 0.0,
                "similarity_search_ms": 0.0,
                "synthesis_ms": 0.0,
                "total_response_ms": round((time.perf_counter() - t_total_start) * 1000.0, 3),
                "cache_hit": False,
            }
        )
        return {
            "answer": OUT_OF_DOMAIN_REFUSAL,
            "grounded": False,
            "refused": True,
            "reason": "insufficient_source_relevance",
            "sources": [],
            "top_score": top_score,
            "timings_ms": timings,
        }

    def _is_risk_severity_query(self, query: str) -> bool:
        low = query.lower()
        return any(re.search(pat, low) for pat in RISK_SEVERITY_PATTERNS)

    def _is_current_scan_query(self, query: str) -> bool:
        low = query.lower()
        return any(re.search(pat, low) for pat in CURRENT_SCAN_PATTERNS)

    def _is_model_eval_query(self, query: str) -> bool:
        low = query.lower()
        return any(re.search(pat, low) for pat in MODEL_EVAL_QUERY_PATTERNS)

    def _is_ai_diagnostic_capability_query(self, query: str) -> bool:
        low = query.lower()
        return any(re.search(pat, low) for pat in AI_DIAGNOSTIC_CAPABILITY_PATTERNS)

    def _is_symptom_query(self, query: str) -> bool:
        low = query.lower()
        return any(re.search(pat, low) for pat in SYMPTOM_QUERY_PATTERNS)

    def _is_comparison_query(self, query: str) -> bool:
        low = query.lower()
        return any(re.search(pat, low) for pat in COMPARISON_QUERY_PATTERNS)

    def _mentioned_categories_ordered(self, query: str) -> list[str]:
        """Return matched category keys in the exact order they appear in ``query``."""
        low = query.lower()
        matches: list[tuple[int, str]] = []
        for key, patterns in CATEGORY_KEYWORDS.items():
            positions = [
                m.start()
                for pat in patterns
                if (m := re.search(pat, low)) is not None
            ]
            if positions:
                matches.append((min(positions), key))
        matches.sort(key=lambda item: item[0])
        return [key for _, key in matches]

    def _mentioned_categories(self, query: str) -> set[str]:
        return set(self._mentioned_categories_ordered(query))

    def _filter_relevant_hits(
        self,
        hits: list[dict[str, Any]],
        min_score: float,
        max_hits: int,
        score_gap: float = MAX_RELATIVE_SCORE_GAP,
        allowed_categories: set[str] | None = None,
        exclude_category_sections: bool = False,
        exclude_benchmark_sections: bool = False,
    ) -> list[dict[str, Any]]:
        """Filter retrieved KB hits by threshold, score gap, and category relevance."""
        category_section_values = set(CATEGORY_SECTION_MAP.values())
        allowed_section_names = (
            {CATEGORY_SECTION_MAP[k] for k in allowed_categories if k in CATEGORY_SECTION_MAP}
            if allowed_categories is not None
            else None
        )

        eligible: list[dict[str, Any]] = []
        for hit in hits:
            score = float(hit.get("score", 0.0))
            if score < min_score:
                continue
            if (
                exclude_benchmark_sections
                and hit.get("source_file") == "neurovision_model_limitations.md"
                and hit.get("section") in BENCHMARK_SECTIONS
            ):
                continue
            is_cat_section = (
                hit.get("source_file") == "four_categories_overview.md"
                and hit.get("section") in category_section_values
            )
            if exclude_category_sections and is_cat_section:
                continue
            if (
                allowed_section_names is not None
                and is_cat_section
                and hit.get("section") not in allowed_section_names
            ):
                continue
            eligible.append(hit)

        if not eligible:
            return []

        best_score = float(eligible[0]["score"])
        deduped: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for hit in eligible:
            if float(hit["score"]) < best_score - score_gap:
                continue
            key = (hit["source_file"], hit["section"])
            if key in seen:
                continue
            seen.add(key)
            deduped.append(hit)
            if len(deduped) >= max_hits:
                break
        return deduped

    def _format_current_prediction_block(
        self,
        active_prediction: dict[str, Any],
    ) -> str:
        """Build a concise, non-diagnostic summary of the current session model output."""
        raw_cls = str(active_prediction.get("predicted_class", "")).strip().lower()
        pred_label = CLASS_DISPLAY_MAP.get(
            raw_cls, str(active_prediction.get("predicted_class", "Unknown"))
        )
        conf_pct = float(active_prediction.get("confidence", 0.0)) * 100.0

        margin_line = ""
        probs = active_prediction.get("probabilities")
        if isinstance(probs, dict) and len(probs) >= 2:
            ordered = sorted(
                ((str(k), float(v)) for k, v in probs.items()),
                key=lambda item: item[1],
                reverse=True,
            )
            runner_key, runner_val = ordered[1]
            runner_label = CLASS_DISPLAY_MAP.get(runner_key.strip().lower(), runner_key)
            gap_pp = (ordered[0][1] - runner_val) * 100.0
            margin_line = (
                f"\n- **Runner-up Class:** {runner_label} ({runner_val * 100.0:.2f}%, "
                f"gap {gap_pp:.2f} pp)"
            )

        return (
            "**Current Session Model Output (Image-Level Score Only — Not a Diagnosis):**\n"
            f"- **Predicted Category:** **{pred_label}**\n"
            f"- **Top Softmax Score:** {conf_pct:.2f}% (uncalibrated model output, "
            "not clinical certainty)"
            f"{margin_line}"
        )

    def _hits_to_bullets_and_sources(
        self,
        hits: list[dict[str, Any]],
        query: str,
        max_lines: int = 2,
        max_chars: int = 360,
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """Format filtered KB hits into concise grounded bullets and citations."""
        bullet_lines: list[str] = []
        sources: list[dict[str, Any]] = []
        for hit in hits:
            excerpt = self._extract_grounded_excerpt(hit, query, max_lines=max_lines)
            if len(excerpt) > max_chars:
                # Trim cleanly at the last sentence boundary before max_chars when possible.
                sentences = re.split(r"(?<=[.!?])\s+", excerpt)
                kept: list[str] = []
                total_len = 0
                for sent in sentences:
                    added = len(sent) + (1 if kept else 0)
                    if kept and total_len + added > max_chars:
                        break
                    kept.append(sent)
                    total_len += added
                excerpt = " ".join(kept)
                if len(excerpt) > max_chars + 120:
                    trimmed = excerpt[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:")
                    excerpt = trimmed + "…"
            bullet_lines.append(f"- **{hit['section']}:** {excerpt}")
            sources.append(
                {
                    "doc_title": hit["doc_title"],
                    "source_file": hit["source_file"],
                    "section": hit["section"],
                    "similarity": round(float(hit["score"]), 4),
                }
            )
        return bullet_lines, sources

    def _extract_grounded_excerpt(
        self,
        chunk: dict[str, Any],
        query: str,
        max_lines: int = 4,
    ) -> str:
        """Pick the most relevant sentences/bullet points verbatim from a chunk."""
        body = chunk["content"]
        header = f"{chunk['doc_title']} — {chunk['section']}"
        if body.startswith(header):
            body = body[len(header):].strip()

        q_terms = {
            tok
            for tok in re.findall(r"[a-z0-9]+", query.lower())
            if (len(tok) > 2 or tok in {"t1", "t2"}) and tok not in STOP_WORDS
        }

        candidates: list[str] = []
        for line in body.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("- "):
                candidates.append(stripped[2:].strip())
            else:
                parts = re.split(r"(?<=[.!?])\s+", stripped)
                candidates.extend(p.strip() for p in parts if p.strip())

        if not candidates:
            return body.strip()

        term_sets = [
            set(re.findall(r"[a-z0-9]+", cand.lower()))
            for cand in candidates
        ]
        remaining_indices = list(range(len(candidates)))
        covered_terms: set[str] = set()
        chosen_indices: list[int] = []

        for _ in range(min(max_lines, len(candidates))):
            best_idx = max(
                remaining_indices,
                key=lambda idx: (
                    len((q_terms - covered_terms) & term_sets[idx]),
                    len(q_terms & term_sets[idx]),
                    -idx,
                ),
            )
            chosen_indices.append(best_idx)
            remaining_indices.remove(best_idx)
            covered_terms.update(q_terms & term_sets[best_idx])

        chosen_indices.sort()
        return " ".join(candidates[i] for i in chosen_indices)

    def answer_question(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = MIN_SIMILARITY_SCORE,
        active_prediction: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate an offline, evidence-grounded answer with exact source citations.

        Returns:
            Dictionary with keys ``answer``, ``grounded``, ``refused``,
            ``reason``, ``sources``, and ``top_score``.
        """
        t_total_start = time.perf_counter()
        clean_query = (query or "").strip()
        if not clean_query:
            return {
                "answer": "Please enter a question about brain MRI concepts, the four supported categories, Grad-CAM, or NEUROVISION AI limitations.",
                "grounded": False,
                "refused": True,
                "reason": "empty_query",
                "sources": [],
                "top_score": 0.0,
                "timings_ms": {
                    "query_embed_ms": 0.0,
                    "similarity_search_ms": 0.0,
                    "synthesis_ms": 0.0,
                    "total_response_ms": round((time.perf_counter() - t_total_start) * 1000.0, 3),
                    "cache_hit": False,
                },
            }

        if self._is_disallowed_topic(clean_query) or not self._is_in_domain_query(clean_query):
            return self._out_of_domain_response(t_total_start)

        if self._is_personal_medical_query(clean_query):
            return {
                "answer": (
                    "I cannot provide personal medical diagnoses, confirm MRI findings, "
                    "recommend treatments, or give medication advice. This offline Brain "
                    "Knowledge Assistant provides **general educational information only** "
                    "and explains NEUROVISION AI's model outputs and limitations. Please "
                    "consult a qualified radiologist or physician for clinical evaluation."
                ),
                "grounded": False,
                "refused": True,
                "reason": "personal_medical_advice_refused",
                "sources": [],
                "top_score": 0.0,
                "timings_ms": {
                    "query_embed_ms": 0.0,
                    "similarity_search_ms": 0.0,
                    "synthesis_ms": 0.0,
                    "total_response_ms": round((time.perf_counter() - t_total_start) * 1000.0, 3),
                    "cache_hit": False,
                },
            }

        # 1. AI diagnostic capability / "Can this AI confirm cancer?" -> safe non-diagnostic answer.
        if self._is_ai_diagnostic_capability_query(clean_query):
            lim_query = (
                "No clinical diagnosis cannot confirm cancer preliminary educational "
                "research review aid qualified radiologist human-in-the-loop"
            )
            batched_hits, ret_timings = self.retrieve_batch([lim_query], top_k=len(self._chunks))
            hits = batched_hits[0]
            top_score = float(hits[0]["score"]) if hits else 0.0
            lim_hits = [
                h for h in hits
                if h.get("source_file") == "neurovision_model_limitations.md"
                and h.get("section") == "Critical Limitations & Safety Boundaries"
            ]
            relevant = lim_hits[:1] if lim_hits else self._filter_relevant_hits(
                hits,
                min_score=min_score,
                max_hits=1,
                score_gap=0.18,
                exclude_category_sections=True,
                exclude_benchmark_sections=True,
            )

            t_synth_start = time.perf_counter()
            bullet_lines, sources = self._hits_to_bullets_and_sources(
                relevant, lim_query, max_lines=2, max_chars=420
            )
            parts = [
                "**No — NEUROVISION AI Cannot Confirm Cancer or Diagnose Disease**\n"
                "This system provides preliminary, image-level 4-class research/educational "
                "review assistance only. It is **not** a medical device, cannot confirm or "
                "rule out cancer, and must never replace evaluation by a qualified radiologist."
            ]
            if active_prediction:
                parts.append(self._format_current_prediction_block(active_prediction))
            if bullet_lines:
                parts.append("**Documented Limitations:**\n" + "\n".join(bullet_lines))
            parts.append(
                "*Educational information only — not a medical diagnosis. "
                "A qualified radiologist must make all clinical interpretations.*"
            )
            t_synth_ms = (time.perf_counter() - t_synth_start) * 1000.0
            return {
                "answer": "\n\n".join(parts),
                "grounded": bool(sources),
                "refused": False,
                "reason": "ai_diagnostic_limitation_explained",
                "sources": sources,
                "top_score": top_score,
                "timings_ms": {
                    **ret_timings,
                    "synthesis_ms": round(t_synth_ms, 3),
                    "total_response_ms": round((time.perf_counter() - t_total_start) * 1000.0, 3),
                },
            }

        # 2. Risk, severity, staging, or cancer-grade questions -> direct limitation response.
        if self._is_risk_severity_query(clean_query):
            lim_query = (
                "image-level classification limitations tumour grades clinical diagnosis "
                "softmax scores not certainty"
            )
            batched_hits, ret_timings = self.retrieve_batch([lim_query], top_k=6)
            hits = batched_hits[0]
            top_score = float(hits[0]["score"]) if hits else 0.0
            relevant = self._filter_relevant_hits(
                hits,
                min_score=min_score,
                max_hits=1,
                score_gap=0.18,
                exclude_category_sections=True,
            )

            t_synth_start = time.perf_counter()
            bullet_lines, sources = self._hits_to_bullets_and_sources(
                relevant, lim_query, max_lines=2, max_chars=340
            )

            parts = [
                "**Risk, Severity & Cancer Grade Cannot Be Determined**\n"
                "NEUROVISION AI cannot determine risk level, clinical severity, benign vs. "
                "malignant status, staging, or cancer grade. It performs 4-class image-level "
                "classification only — not diagnostic or grading assessment."
            ]
            if active_prediction:
                parts.append(self._format_current_prediction_block(active_prediction))
            if bullet_lines:
                parts.append("**Relevant Model Limitations:**\n" + "\n".join(bullet_lines))
            parts.append(
                "*Educational information only — not a medical diagnosis. "
                "A qualified radiologist must assess severity, risk, and clinical findings.*"
            )
            t_synth_ms = (time.perf_counter() - t_synth_start) * 1000.0
            return {
                "answer": "\n\n".join(parts),
                "grounded": True,
                "refused": False,
                "reason": "risk_severity_limitation_explained",
                "sources": sources,
                "top_score": top_score,
                "timings_ms": {
                    **ret_timings,
                    "synthesis_ms": round(t_synth_ms, 3),
                    "total_response_ms": round((time.perf_counter() - t_total_start) * 1000.0, 3),
                },
            }

        # 2. Current-scan / tumor-presence questions -> prioritize session model output first.
        if self._is_current_scan_query(clean_query):
            mentioned = self._mentioned_categories(clean_query)
            if active_prediction:
                pred_key = str(active_prediction.get("predicted_class", "")).strip().lower()
                pred_label = CLASS_DISPLAY_MAP.get(pred_key, pred_key or "unknown")
                ctx_query = (
                    f"image-level classification softmax probability score not clinical diagnosis "
                    f"{pred_label}"
                )
                allowed = mentioned if mentioned else {pred_key}
            else:
                ctx_query = "image-level classification softmax probability score not clinical diagnosis"
                allowed = mentioned if mentioned else set()

            batched_hits, ret_timings = self.retrieve_batch([ctx_query], top_k=6)
            hits = batched_hits[0]
            top_score = float(hits[0]["score"]) if hits else 0.0
            relevant = self._filter_relevant_hits(
                hits,
                min_score=min_score,
                max_hits=1,
                score_gap=0.18,
                allowed_categories=allowed,
                exclude_category_sections=not bool(mentioned),
            )

            t_synth_start = time.perf_counter()
            bullet_lines, sources = self._hits_to_bullets_and_sources(
                relevant, ctx_query, max_lines=2, max_chars=340
            )

            if active_prediction:
                raw_cls = str(active_prediction.get("predicted_class", "")).strip().lower()
                pred_label = CLASS_DISPLAY_MAP.get(
                    raw_cls, str(active_prediction.get("predicted_class", "Unknown"))
                )
                parts = [
                    self._format_current_prediction_block(active_prediction),
                    (
                        "**What This Means:** The model assigned its highest relative score to "
                        f"**{pred_label}** for this single 2D image. This score is an "
                        "**uncalibrated image-level model output** — it does **not** confirm "
                        "the presence or absence of a tumour and is **not** a medical diagnosis."
                    ),
                ]
                reason = "current_scan_model_output_explained"
            else:
                parts = [
                    "**No Active MRI Analysis in This Session**\n"
                    "No MRI scan has been analyzed yet, so I cannot report a current model output. "
                    "Upload an image under **MRI Analysis** to run EfficientNetB0 classification."
                ]
                reason = "no_active_scan_available"

            if bullet_lines:
                parts.append("**Relevant Context:**\n" + "\n".join(bullet_lines))
            parts.append(
                "*Educational information only — not a medical diagnosis. "
                "A qualified radiologist must make all clinical interpretations.*"
            )
            t_synth_ms = (time.perf_counter() - t_synth_start) * 1000.0
            return {
                "answer": "\n\n".join(parts),
                "grounded": True,
                "refused": False,
                "reason": reason,
                "sources": sources,
                "top_score": top_score,
                "timings_ms": {
                    **ret_timings,
                    "synthesis_ms": round(t_synth_ms, 3),
                    "total_response_ms": round((time.perf_counter() - t_total_start) * 1000.0, 3),
                },
            }

        # 3. Symptom queries -> be transparent when KB lacks symptom lists (never fabricate).
        mentioned_ordered = self._mentioned_categories_ordered(clean_query)
        mentioned = set(mentioned_ordered)
        if self._is_symptom_query(clean_query):
            batched_hits, ret_timings = self.retrieve_batch([clean_query], top_k=len(self._chunks))
            hits = batched_hits[0]
            top_score = float(hits[0]["score"]) if hits else 0.0

            if mentioned_ordered:
                best_by_cat: dict[str, dict[str, Any]] = {}
                for h in hits:
                    if h.get("source_file") != "four_categories_overview.md":
                        continue
                    for key in mentioned_ordered:
                        if key in best_by_cat:
                            continue
                        if h.get("section") == CATEGORY_SECTION_MAP[key]:
                            best_by_cat[key] = h
                relevant = [
                    best_by_cat[key]
                    for key in mentioned_ordered
                    if key in best_by_cat and float(best_by_cat[key].get("score", 0.0)) >= min_score
                ]
                subject = ", ".join(CLASS_DISPLAY_MAP[k] for k in mentioned_ordered)
            else:
                relevant = self._filter_relevant_hits(
                    hits,
                    min_score=min_score,
                    max_hits=2,
                    score_gap=MAX_RELATIVE_SCORE_GAP,
                    exclude_benchmark_sections=True,
                )
                subject = "brain tumors"

            t_synth_start = time.perf_counter()
            direct_mentions: list[str] = []
            for h in relevant:
                for sent in re.split(r"(?<=[.!?])\s+", h.get("content", "")):
                    cleaned_sent = re.sub(r"\s+", " ", sent).strip()
                    if "symptom" in cleaned_sent.lower():
                        direct_mentions.append(f"- **{h['section']}:** {cleaned_sent}")

            bullet_lines, sources = self._hits_to_bullets_and_sources(
                relevant,
                clean_query,
                max_lines=3 if len(relevant) == 1 else 2,
                max_chars=520 if len(relevant) == 1 else 360,
            )

            parts = [
                f"**Limited Symptom Information in Curated Knowledge Base**\n"
                f"NEUROVISION AI's current curated local references do **not** contain a "
                f"detailed clinical symptom list for **{subject}**. To avoid fabricating "
                "medical facts, I cannot list symptoms that are not present in the local "
                "knowledge base."
            ]
            if direct_mentions:
                parts.append(
                    "**Direct Symptom-Related Mention in Local References:**\n"
                    + "\n".join(direct_mentions)
                )
            if bullet_lines:
                parts.append(
                    "**General Category Reference (Not a Symptom List):**\n"
                    + "\n".join(bullet_lines)
                )
            parts.append(
                "*For symptom evaluation, please consult peer-reviewed clinical references "
                "or a qualified physician/neurologist. Educational information only — not "
                "a medical diagnosis.*"
            )
            t_synth_ms = (time.perf_counter() - t_synth_start) * 1000.0
            return {
                "answer": "\n\n".join(parts),
                "grounded": bool(sources),
                "refused": False,
                "reason": "symptom_details_unavailable_in_kb",
                "sources": sources,
                "top_score": top_score,
                "timings_ms": {
                    **ret_timings,
                    "synthesis_ms": round(t_synth_ms, 3),
                    "total_response_ms": round((time.perf_counter() - t_total_start) * 1000.0, 3),
                },
            }

        # 4. General educational queries -> retrieve only the most relevant KB context.
        exclude_benchmarks = not self._is_model_eval_query(clean_query)
        is_comparison = self._is_comparison_query(clean_query)
        is_mri_seq_query = (not mentioned) and bool(
            re.search(r"\b(mri\s+sequences?|common\s+sequences?|sequences?|t1|t2|flair)\b", clean_query.lower())
        )
        if len(mentioned_ordered) >= 2:
            retrieve_k = len(self._chunks)
        elif is_mri_seq_query:
            retrieve_k = len(self._chunks)
        else:
            retrieve_k = max(int(top_k), 6)
        batched_hits, ret_timings = self.retrieve_batch([clean_query], top_k=retrieve_k)
        hits = batched_hits[0]
        top_score = float(hits[0]["score"]) if hits else 0.0

        # 4a. Multi-category comparison -> guarantee every requested category side-by-side.
        if is_comparison and len(mentioned_ordered) >= 2:
            best_by_cat: dict[str, dict[str, Any]] = {}
            for h in hits:
                if h.get("source_file") != "four_categories_overview.md":
                    continue
                for key in mentioned_ordered:
                    if key in best_by_cat:
                        continue
                    if h.get("section") == CATEGORY_SECTION_MAP[key]:
                        best_by_cat[key] = h

            ordered_hits: list[tuple[str, dict[str, Any]]] = [
                (key, best_by_cat[key])
                for key in mentioned_ordered
                if key in best_by_cat
            ]
            if len(ordered_hits) >= 2:
                t_synth_start = time.perf_counter()
                col_labels = [CLASS_DISPLAY_MAP[k] for k, _ in ordered_hits]
                overview_cells: list[str] = []
                source_cells: list[str] = []
                sources: list[dict[str, Any]] = []

                for _, hit in ordered_hits:
                    excerpt = self._extract_grounded_excerpt(hit, clean_query, max_lines=3)
                    excerpt = re.sub(r"\s+", " ", excerpt).replace("|", "\\|").strip()
                    overview_cells.append(excerpt)
                    score_val = round(float(hit["score"]), 4)
                    source_cells.append(
                        f"`{hit['source_file']}` — {hit['section']} (`{score_val:.4f}`)"
                    )
                    sources.append(
                        {
                            "doc_title": hit["doc_title"],
                            "source_file": hit["source_file"],
                            "section": hit["section"],
                            "similarity": score_val,
                        }
                    )

                header = "| Aspect | " + " | ".join(col_labels) + " |"
                sep = "|---|" + "|".join("---" for _ in col_labels) + "|"
                row_overview = "| **Grounded Overview** | " + " | ".join(overview_cells) + " |"
                row_source = "| **Source Reference** | " + " | ".join(source_cells) + " |"
                title_cats = " vs. ".join(col_labels)

                answer = (
                    f"**Side-by-Side Comparison: {title_cats}**\n\n"
                    f"{header}\n{sep}\n{row_overview}\n{row_source}\n\n"
                    "*Educational information only — grounded strictly in NEUROVISION AI's "
                    "curated local references, not a medical diagnosis. A qualified "
                    "radiologist must make all clinical interpretations.*"
                )
                t_synth_ms = (time.perf_counter() - t_synth_start) * 1000.0
                return {
                    "answer": answer,
                    "grounded": True,
                    "refused": False,
                    "reason": "grounded_comparison",
                    "sources": sources,
                    "top_score": top_score,
                    "timings_ms": {
                        **ret_timings,
                        "synthesis_ms": round(t_synth_ms, 3),
                        "total_response_ms": round((time.perf_counter() - t_total_start) * 1000.0, 3),
                    },
                }

        if is_mri_seq_query:
            seq_hits = [
                h for h in hits
                if float(h.get("score", 0.0)) >= min_score
                and h.get("source_file") == "brain_mri_basics.md"
                and h.get("section") == "Common MRI Sequences"
            ]
            relevant = seq_hits[:1] if seq_hits else self._filter_relevant_hits(
                hits,
                min_score=min_score,
                max_hits=min(int(top_k), 2),
                score_gap=MAX_RELATIVE_SCORE_GAP,
                exclude_benchmark_sections=exclude_benchmarks,
            )
        elif len(mentioned) >= 2:
            # Prefer exact overview sections for every category explicitly named in the query.
            wanted_sections = {CATEGORY_SECTION_MAP[k] for k in mentioned if k in CATEGORY_SECTION_MAP}
            cat_hits = [
                h for h in hits
                if float(h.get("score", 0.0)) >= min_score
                and h.get("source_file") == "four_categories_overview.md"
                and h.get("section") in wanted_sections
            ]
            relevant = self._filter_relevant_hits(
                cat_hits if cat_hits else hits,
                min_score=min_score,
                max_hits=len(mentioned),
                score_gap=0.25 if cat_hits else MAX_RELATIVE_SCORE_GAP,
                allowed_categories=mentioned,
                exclude_benchmark_sections=exclude_benchmarks,
            )
        else:
            max_hits = min(int(top_k), 2)
            relevant = self._filter_relevant_hits(
                hits,
                min_score=min_score,
                max_hits=max_hits,
                score_gap=MAX_RELATIVE_SCORE_GAP,
                allowed_categories=mentioned if mentioned else None,
                exclude_benchmark_sections=exclude_benchmarks,
            )

        if not relevant:
            return self._out_of_domain_response(
                t_total_start,
                top_score=top_score,
                ret_timings=ret_timings,
            )

        t_synth_start = time.perf_counter()
        excerpt_lines = 3 if len(relevant) == 1 else 2
        excerpt_query = (
            "T1 T2 FLAIR sequences"
            if is_mri_seq_query and relevant[0].get("section") == "Common MRI Sequences"
            else clean_query
        )
        bullet_lines, sources = self._hits_to_bullets_and_sources(
            relevant,
            excerpt_query,
            max_lines=excerpt_lines,
            max_chars=480 if excerpt_lines == 3 else 360,
        )

        context_block = ""
        if active_prediction and any(
            kw in clean_query.lower()
            for kw in ("probability", "score", "grad-cam", "gradcam", "softmax")
        ):
            raw_cls = str(active_prediction.get("predicted_class", "")).strip().lower()
            pred_label = CLASS_DISPLAY_MAP.get(
                raw_cls, str(active_prediction.get("predicted_class", "N/A"))
            )
            conf = float(active_prediction.get("confidence", 0.0)) * 100.0
            context_block = (
                "\n\n**Current Session Note (Model Output Only — Not a Diagnosis):** "
                f"Latest prediction is **{pred_label}** ({conf:.2f}%), an uncalibrated "
                "image-level softmax score."
            )

        answer = (
            "Based on NEUROVISION AI's curated local references:\n\n"
            + "\n".join(bullet_lines)
            + context_block
            + "\n\n*Educational information only — not a medical diagnosis. "
            "A qualified radiologist must make all clinical interpretations.*"
        )

        t_synth_ms = (time.perf_counter() - t_synth_start) * 1000.0
        return {
            "answer": answer,
            "grounded": True,
            "refused": False,
            "reason": "grounded_in_knowledge_base",
            "sources": sources,
            "top_score": top_score,
            "timings_ms": {
                **ret_timings,
                "synthesis_ms": round(t_synth_ms, 3),
                "total_response_ms": round((time.perf_counter() - t_total_start) * 1000.0, 3),
            },
        }

    def generate_prediction_review_summary(
        self,
        predicted_class: str,
        confidence: float,
        probabilities: dict[str, float],
        review_status: str = "Pending Radiologist Review",
        gradcam_layer: str = "top_conv",
        top_k: int = 2,
        min_score: float = MIN_SIMILARITY_SCORE,
    ) -> dict[str, Any]:
        """Generate a grounded preliminary review summary tied to an AI prediction.

        Retrieves relevant educational context from the local FAISS + MiniLM
        knowledge base using the EfficientNet-B0 predicted category and review
        context. Never invents medical references, patient details, symptoms,
        or confirmed diagnoses.
        """
        display_map = {
            "glioma": "Glioma",
            "meningioma": "Meningioma",
            "notumor": "No Tumor",
            "pituitary": "Pituitary",
        }
        raw_key = str(predicted_class or "").strip().lower()
        display_label = display_map.get(raw_key, str(predicted_class or "Unknown"))
        conf_pct = round(float(confidence) * 100.0, 2)

        t_sum_start = time.perf_counter()
        cat_query = f"{display_label} brain MRI category overview characteristics"
        lim_query = "EfficientNetB0 softmax probability score Grad-CAM limitations"

        # Single batched embedding encode for both queries instead of 2 sequential encodes.
        (raw_cat_hits, raw_lim_hits), ret_timings = self.retrieve_batch(
            [cat_query, lim_query],
            top_k=max(top_k, 2),
        )
        cat_hits = [h for h in raw_cat_hits[:top_k] if float(h["score"]) >= min_score]
        lim_hits = [h for h in raw_lim_hits[:2] if float(h["score"]) >= min_score]

        # If category itself is unsupported or no relevant chunk met threshold, return fallback.
        is_known_class = raw_key in display_map

        if not is_known_class or not cat_hits:
            fallback_msg = (
                "No sufficiently relevant medical reference entry was found in the "
                f"local knowledge base for category '{display_label}'. No medical "
                "information has been invented. Please consult peer-reviewed "
                "radiology literature and a qualified radiologist."
            )
            return {
                "predicted_category": display_label,
                "predicted_class_key": raw_key,
                "model_confidence": float(confidence),
                "model_confidence_pct": f"{conf_pct:.2f}%",
                "relevant_medical_information": [],
                "prediction_limitations": [
                    "Model scores are uncalibrated image-level softmax outputs, not clinical certainty.",
                    "Grad-CAM highlights relative attention only — not confirmed tumour boundaries or localization.",
                    "This prototype does not replace evaluation by a qualified radiologist.",
                ],
                "source_references": [],
                "radiologist_review_status": str(review_status),
                "grounded": False,
                "fallback_used": True,
                "fallback_message": fallback_msg,
                "disclaimer": (
                    "Educational RAG summary only — NOT a confirmed medical diagnosis."
                ),
            }

        seen: set[tuple[str, str]] = set()
        medical_info: list[str] = []
        limitation_lines: list[str] = []
        sources: list[dict[str, Any]] = []

        for hit in cat_hits:
            key = (hit["source_file"], hit["section"])
            if key in seen:
                continue
            seen.add(key)
            excerpt = self._extract_grounded_excerpt(hit, cat_query, max_lines=3)
            medical_info.append(f"{hit['section']}: {excerpt}")
            sources.append(
                {
                    "doc_title": hit["doc_title"],
                    "source_file": hit["source_file"],
                    "section": hit["section"],
                    "similarity": round(float(hit["score"]), 4),
                }
            )

        for hit in lim_hits:
            key = (hit["source_file"], hit["section"])
            if key in seen:
                continue
            seen.add(key)
            excerpt = self._extract_grounded_excerpt(hit, lim_query, max_lines=2)
            limitation_lines.append(f"{hit['section']}: {excerpt}")
            sources.append(
                {
                    "doc_title": hit["doc_title"],
                    "source_file": hit["source_file"],
                    "section": hit["section"],
                    "similarity": round(float(hit["score"]), 4),
                }
            )

        ordered = sorted(probabilities.items(), key=lambda item: float(item[1]), reverse=True)
        if len(ordered) >= 2:
            margin_pp = (float(ordered[0][1]) - float(ordered[1][1])) * 100.0
            runner_up = display_map.get(str(ordered[1][0]).lower(), str(ordered[1][0]))
            limitation_lines.insert(
                0,
                f"Prediction margin: top score is {conf_pct:.2f}% vs runner-up "
                f"{runner_up} ({float(ordered[1][1]) * 100.0:.2f}%, gap {margin_pp:.2f} pp). "
                f"Grad-CAM layer '{gradcam_layer}' reflects attention only, not tumour location.",
            )

        return {
            "predicted_category": display_label,
            "predicted_class_key": raw_key,
            "model_confidence": float(confidence),
            "model_confidence_pct": f"{conf_pct:.2f}%",
            "relevant_medical_information": medical_info,
            "prediction_limitations": limitation_lines,
            "source_references": sources,
            "radiologist_review_status": str(review_status),
            "grounded": True,
            "fallback_used": False,
            "fallback_message": "",
            "disclaimer": (
                "Educational grounded retrieval summary only — NOT a confirmed "
                "medical diagnosis. A qualified radiologist must make the final interpretation."
            ),
            "timings_ms": {
                **ret_timings,
                "total_summary_ms": round((time.perf_counter() - t_sum_start) * 1000.0, 3),
            },
        }


_CACHED_RAG: LocalBrainRAG | None = None


def is_rag_initialized() -> bool:
    """Return True if the local RAG singleton is already warm in memory."""
    return _CACHED_RAG is not None


def read_kb_index_metadata(
    kb_dir: Path = KNOWLEDGE_BASE_DIR,
    index_dir: Path = RAG_INDEX_DIR,
) -> dict[str, Any]:
    """Read lightweight KB/index metadata with ZERO heavy ML imports."""
    meta_file = Path(index_dir) / "brain_kb_meta.json"
    if meta_file.is_file():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            return {
                "chunk_count": int(meta.get("chunk_count", 0)),
                "source_files": list(meta.get("source_files", [])),
                "embedding_model": str(meta.get("embedding_model", EMBEDDING_MODEL_NAME)),
                "index_cached_on_disk": True,
            }
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    md_files = sorted(p.name for p in Path(kb_dir).glob("*.md")) if Path(kb_dir).is_dir() else []
    return {
        "chunk_count": 0,
        "source_files": md_files,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "index_cached_on_disk": False,
    }


def get_rag_assistant() -> LocalBrainRAG:
    """Return a lazily initialized singleton instance of :class:`LocalBrainRAG`."""
    global _CACHED_RAG
    if _CACHED_RAG is None:
        _CACHED_RAG = LocalBrainRAG()
    return _CACHED_RAG
