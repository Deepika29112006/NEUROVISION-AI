"""Interactive offline Three.js WebGL 3D Human Brain visualization for NEUROVISION AI.

Renders a stylized, shaded 3D human brain mesh (left & right cerebral
hemispheres with sculpted gyri/sulci ridges, longitudinal fissure, lateral
temporal curve, ridged cerebellum lobes, and pons/medulla brainstem) using a
locally bundled MIT-licensed ``assets/three.min.js`` runtime (zero external CDN
requests at runtime).

Features:
    - Brain-only anatomy (NO full-body human anatomy, NO tumour markers).
    - Dark navy background with cool blue key lighting and cyan Fresnel rim glow.
    - Smooth automatic rotation, mouse/touch drag orbiting, and wheel zoom.
    - Toolbar controls: Front View, Side View, Top View, Zoom +/-, Auto-Rotate, Reset.
    - Subtle animated neural pathway curves and glowing synaptic pulse sparks.
    - Performance-tuned: GPU WebGL, DPR <= 1.5, ~30 FPS cap, auto-pause when
      hidden or off-screen, responsive ResizeObserver, and @st.cache_data HTML caching.

Medical safety:
    Educational anatomical visualization only — NOT a patient-specific 3D
    reconstruction, NOT a tumour localization, and NOT clinical evidence.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parent.parent
THREE_JS_PATH = PROJECT_ROOT / "assets" / "three.min.js"
STATIC_DIR = PROJECT_ROOT / "static"
STATIC_THREE_JS_PATH = STATIC_DIR / "three-new.min.js"
STATIC_THREE_JS_URL = "/app/static/three-new.min.js"
BRAIN_3D_DISCLAIMER = (
    "Educational 3D Brain Visualization — Stylized anatomical mesh only; "
    "NOT a patient-specific 3D reconstruction or 3D tumour localization. "
    "NEUROVISION AI classifies 2D MRI images only."
)

ILLUSTRATIVE_MARKER_LABEL = "Illustrative tumor marker — not actual tumor localization."

_MARKER_CONFIGS: dict[str, dict[str, object]] = {
    "glioma": {
        "label": "Glioma",
        "color": "#FF3030",
        "hex": "0xff3030",
        "pos": (0.62, 0.36, 0.38),
        "scale": (1.0, 0.92, 1.08),
        "radius": 0.22,
        "region": "General intra-axial zone",
    },
    "meningioma": {
        "label": "Meningioma",
        "color": "#FF5D8F",
        "hex": "0xff5d8f",
        "pos": (0.94, 0.72, 0.24),
        "scale": (1.15, 0.62, 1.12),
        "radius": 0.21,
        "region": "General extra-axial surface",
    },
    "pituitary": {
        "label": "Pituitary",
        "color": "#B57BFF",
        "hex": "0xb57bff",
        "pos": (0.0, -0.44, 0.14),
        "scale": (1.0, 0.88, 1.0),
        "radius": 0.17,
        "region": "General sella-region zone",
    },
}


def _normalize_marker_key(predicted_class: str | None) -> str:
    """Return a supported tumour marker key or empty string for No Tumor / None."""
    if not predicted_class:
        return ""
    key = str(predicted_class).strip().lower().replace(" ", "").replace("-", "").replace("_", "")
    if key in _MARKER_CONFIGS:
        return key
    return ""


@st.cache_data(show_spinner=False)
def _load_local_three_js(path_str: str, mtime: float) -> str:
    """Read and cache the local MIT-licensed Three.js bundle safely."""
    _ = mtime
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(
            f"Local Three.js bundle not found at {path}. "
            "Expected MIT-licensed assets/three.min.js for offline rendering."
        )
    content = path.read_text(encoding="utf-8")
    # Prevent any literal closing script sequence from terminating the inline tag.
    return content.replace("</script>", "<\\/script>")


def _ensure_static_three_js(source_path: Path = THREE_JS_PATH) -> bool:
    """Expose the existing local assets/three.min.js under static/ for Streamlit serving.

    Uses an OS hard link when possible so zero extra disk space is duplicated,
    falling back to copying only if hard-linking is unsupported on the filesystem.
    """
    if not source_path.is_file():
        return False
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    if STATIC_THREE_JS_PATH.is_file():
        try:
            src_stat = source_path.stat()
            dst_stat = STATIC_THREE_JS_PATH.stat()
            if src_stat.st_size == dst_stat.st_size and int(src_stat.st_mtime) == int(dst_stat.st_mtime):
                return True
            STATIC_THREE_JS_PATH.unlink()
        except OSError:
            pass
    try:
        os.link(source_path, STATIC_THREE_JS_PATH)
        return True
    except OSError:
        try:
            shutil.copy2(source_path, STATIC_THREE_JS_PATH)
            return True
        except OSError:
            return False


@st.cache_data(show_spinner=False)
def _build_brain_3d_html_cached(
    height: int,
    compact: bool,
    show_caption: bool,
    three_js_mtime: float,
    marker_key: str = "",
    frameless: bool = False,
    embed_inline: bool = False,
) -> str:
    """Build and cache the fully self-contained offline Three.js HTML page."""
    if not embed_inline and _ensure_static_three_js(THREE_JS_PATH):
        version = int(three_js_mtime)
        three_js_script_tag = (
            f'<script src="{STATIC_THREE_JS_URL}?v={version}"></script>'
        )
    else:
        three_js_source = _load_local_three_js(str(THREE_JS_PATH), three_js_mtime)
        three_js_script_tag = f"<script>\n{three_js_source}\n</script>"
    marker_cfg = _MARKER_CONFIGS.get(marker_key) if not frameless else None

    canvas_height = max(210, height - (42 if show_caption else 8))
    hemisphere_seg_u = 64 if compact else 96
    hemisphere_seg_v = 44 if compact else 68
    cerebellum_seg = 28 if compact else 40
    pathway_count = 14 if compact else 24
    ambient_count = 160 if frameless else (70 if compact else 140)
    # Frameless landing view: ~18% smaller (4.65 -> 5.65) and lifted slightly upward.
    default_distance = 5.65 if frameless else (5.55 if compact else 5.85)
    brain_y_offset = 0.56 if frameless else 0.08
    ring_y_offset = -0.94 if frameless else -1.42
    default_el = 0.18 if frameless else 0.24

    marker_banner_html = ""
    marker_js = "let markerHalo = null; let markerCore = null;"
    if marker_cfg is not None:
        m_label = str(marker_cfg["label"])
        m_color = str(marker_cfg["color"])
        m_hex = str(marker_cfg["hex"])
        m_px, m_py, m_pz = marker_cfg["pos"]  # type: ignore[misc]
        m_sx, m_sy, m_sz = marker_cfg["scale"]  # type: ignore[misc]
        m_rad = float(marker_cfg["radius"])  # type: ignore[arg-type]
        m_region = str(marker_cfg["region"])
        marker_banner_html = (
            f'<div class="nv3d-marker-banner" id="nv3dMarkerBanner">'
            f'<span class="nv3d-marker-dot" style="background:{m_color};box-shadow:0 0 8px {m_color};"></span>'
            f'<span><strong>{m_label}</strong> ({m_region}) &bull; {ILLUSTRATIVE_MARKER_LABEL}</span>'
            f'</div>'
        )
        marker_js = f"""
  // Illustrative category marker ONLY — not actual tumour position, size, shape, or extent.
  const markerGroup = new THREE.Group();
  markerGroup.position.set({m_px}, {m_py}, {m_pz});
  markerGroup.scale.set({m_sx}, {m_sy}, {m_sz});

  const markerCoreGeo = new THREE.SphereGeometry({m_rad}, 28, 28);
  const markerCoreMat = new THREE.MeshStandardMaterial({{
    color: {m_hex},
    emissive: {m_hex},
    emissiveIntensity: 0.78,
    roughness: 0.25,
    metalness: 0.08,
    transparent: true,
    opacity: 0.88,
    depthTest: true,
    depthWrite: true,
  }});
  const markerCore = new THREE.Mesh(markerCoreGeo, markerCoreMat);
  markerCore.renderOrder = 10;
  markerGroup.add(markerCore);

  const markerHaloGeo = new THREE.SphereGeometry({m_rad * 1.48:.3f}, 24, 24);
  const markerHaloMat = new THREE.MeshBasicMaterial({{
    color: {m_hex},
    transparent: true,
    opacity: 0.28,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    depthTest: true,
  }});
  const markerHalo = new THREE.Mesh(markerHaloGeo, markerHaloMat);
  markerHalo.renderOrder = 9;
  markerGroup.add(markerHalo);

  const markerRingGeo = new THREE.RingGeometry({m_rad * 1.32:.3f}, {m_rad * 1.50:.3f}, 40);
  const markerRingMat = new THREE.MeshBasicMaterial({{
    color: {m_hex},
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.72,
    depthWrite: false,
    depthTest: true,
  }});
  const markerRing = new THREE.Mesh(markerRingGeo, markerRingMat);
  markerRing.rotation.x = Math.PI * 0.35;
  markerRing.renderOrder = 11;
  markerGroup.add(markerRing);

  brainGroup.add(markerGroup);
        """

    caption_text = (
        f"{ILLUSTRATIVE_MARKER_LABEL} Does not represent actual position, size, shape, or extent of a patient's tumour."
        if marker_cfg is not None
        else BRAIN_3D_DISCLAIMER
    )
    caption_html = (
        f'<div class="nv3d-caption">{caption_text}</div>'
        if (show_caption and not frameless)
        else ""
    )

    toolbar_html = (
        ""
        if frameless
        else """
        <div class="nv3d-toolbar" role="group" aria-label="3D brain camera controls">
          <button type="button" data-view="front" title="Front View">Front</button>
          <button type="button" data-view="side" title="Side View">Side</button>
          <button type="button" data-view="top" title="Top View">Top</button>
          <span class="nv3d-sep"></span>
          <button type="button" id="btnZoomIn" title="Zoom In">+</button>
          <button type="button" id="btnZoomOut" title="Zoom Out">&minus;</button>
          <button type="button" id="btnAuto" class="active" title="Toggle Auto-Rotate">Auto</button>
          <button type="button" id="btnReset" title="Reset View">Reset</button>
        </div>
        """
    )

    shell_css = (
        """
    width: 100vw;
    height: 100vh;
    border-radius: 0;
    background: radial-gradient(circle at 50% 48%, #103269 0%, #061633 48%, #020816 100%);
    border: none;
    box-shadow: none;
        """
        if frameless
        else f"""
    width: 100%;
    height: {canvas_height}px;
    border-radius: 18px;
    background: radial-gradient(circle at 50% 42%, #102B58 0%, #07142C 56%, #030916 100%);
    border: 1px solid rgba(41, 151, 255, 0.34);
    box-shadow: 0 12px 34px rgba(0, 110, 255, 0.16), inset 0 0 42px rgba(0, 212, 255, 0.06);
        """
    )

    chrome_html = (
        ""
        if frameless
        else f"""
    <div class="nv3d-badge">3D Anatomical Brain &bull; WebGL</div>
    {marker_banner_html}
    <div class="nv3d-hint">Drag to rotate &bull; Scroll to zoom</div>
    {toolbar_html}
        """
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  html, body {{
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    background: transparent;
    overflow: hidden;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  .nv3d-shell {{
    position: relative;
{shell_css}
    overflow: hidden;
  }}
  #brainMount {{
    width: 100%;
    height: 100%;
    cursor: grab;
    touch-action: none;
  }}
  #brainMount:active {{
    cursor: grabbing;
  }}
  .nv3d-badge {{
    position: absolute;
    top: 12px;
    left: 14px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #BCEEFF;
    background: rgba(6, 22, 48, 0.78);
    border: 1px solid rgba(0, 212, 255, 0.42);
    pointer-events: none;
    z-index: 4;
  }}
  .nv3d-marker-banner {{
    position: absolute;
    top: 40px;
    left: 14px;
    max-width: calc(100% - 28px);
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 10.5px;
    color: #F4F9FF;
    background: rgba(8, 22, 48, 0.86);
    border: 1px solid rgba(255, 255, 255, 0.24);
    pointer-events: none;
    z-index: 4;
  }}
  .nv3d-marker-dot {{
    width: 8px;
    height: 8px;
    border-radius: 999px;
    flex-shrink: 0;
  }}
  .nv3d-toolbar {{
    position: absolute;
    left: 50%;
    bottom: 11px;
    transform: translateX(-50%);
    display: flex;
    align-items: center;
    gap: 4px;
    padding: 4px 7px;
    border-radius: 999px;
    background: rgba(6, 20, 44, 0.82);
    border: 1px solid rgba(41, 151, 255, 0.36);
    box-shadow: 0 4px 16px rgba(0, 10, 30, 0.45);
    z-index: 5;
    white-space: nowrap;
  }}
  .nv3d-toolbar button {{
    background: transparent;
    color: #CFE9FF;
    border: 1px solid transparent;
    border-radius: 999px;
    padding: {"3px 7px" if compact else "4px 9px"};
    font-size: {"10.5px" if compact else "11.5px"};
    font-weight: 600;
    cursor: pointer;
    transition: background 0.16s ease, color 0.16s ease, border-color 0.16s ease;
  }}
  .nv3d-toolbar button:hover {{
    background: rgba(41, 151, 255, 0.24);
    border-color: rgba(0, 212, 255, 0.45);
    color: #FFFFFF;
  }}
  .nv3d-toolbar button.active {{
    background: rgba(0, 180, 255, 0.28);
    border-color: rgba(0, 212, 255, 0.65);
    color: #FFFFFF;
  }}
  .nv3d-sep {{
    width: 1px;
    height: 14px;
    background: rgba(120, 190, 255, 0.28);
    margin: 0 2px;
  }}
  .nv3d-hint {{
    position: absolute;
    top: 12px;
    right: 14px;
    font-size: 10.5px;
    color: rgba(185, 224, 255, 0.68);
    pointer-events: none;
    z-index: 4;
  }}
  .nv3d-fallback {{
    position: absolute;
    inset: 0;
    display: none;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 20px;
    color: #CBE7FF;
    font-size: 13px;
    line-height: 1.5;
  }}
  .nv3d-caption {{
    margin-top: 6px;
    text-align: center;
    font-size: 11px;
    color: rgba(176, 208, 240, 0.82);
  }}
</style>
</head>
<body>
  <div class="nv3d-shell" id="nv3dShell">
    <div id="brainMount"></div>
    {chrome_html}
    <div class="nv3d-fallback" id="nv3dFallback">
      WebGL is unavailable or disabled in this browser.<br />
      Enable hardware acceleration or WebGL to view the interactive 3D brain.
    </div>
  </div>
  {caption_html}

{three_js_script_tag}
<script>
(function () {{
  const shell = document.getElementById("nv3dShell");
  const mount = document.getElementById("brainMount");
  const fallback = document.getElementById("nv3dFallback");

  if (typeof THREE === "undefined") {{
    fallback.style.display = "flex";
    return;
  }}

  let renderer;
  try {{
    renderer = new THREE.WebGLRenderer({{
      antialias: true,
      alpha: true,
      powerPreference: "high-performance",
    }});
  }} catch (err) {{
    fallback.style.display = "flex";
    return;
  }}

  const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
  renderer.setPixelRatio(dpr);
  renderer.setSize(mount.clientWidth || 400, mount.clientHeight || 340);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;
  mount.appendChild(renderer.domElement);

  renderer.domElement.addEventListener("webglcontextlost", function (e) {{
    e.preventDefault();
    fallback.style.display = "flex";
  }});

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(
    36,
    (mount.clientWidth || 400) / Math.max(1, mount.clientHeight || 340),
    0.1,
    100
  );

  // Subtle dark-navy studio lighting with blue key and cyan rim lights.
  scene.add(new THREE.HemisphereLight(0x8fd6ff, 0x0b1f42, 0.72));

  const keyLight = new THREE.DirectionalLight(0xcbeeff, 1.45);
  keyLight.position.set(4.5, 4.2, 5.0);
  scene.add(keyLight);

  const rimCyan = new THREE.DirectionalLight(0x00d9ff, 1.35);
  rimCyan.position.set(-4.8, 1.8, -3.8);
  scene.add(rimCyan);

  const fillBlue = new THREE.DirectionalLight(0x1f6fff, 0.85);
  fillBlue.position.set(0.0, -3.5, 2.5);
  scene.add(fillBlue);

  const brainGroup = new THREE.Group();
  scene.add(brainGroup);

  // Deterministic pseudo-random helper for reproducible anatomy & pathways.
  let seed = 42;
  function rand() {{
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  }}

  // Domain-warped ridged trigonometric noise for rounded gyri crests & recessed sulci grooves.
  function ridgedGyriNoise(x, y, z, side) {{
    const wx = x + 0.16 * Math.sin(y * 5.2 + z * 4.4);
    const wy = y + 0.15 * Math.cos(z * 5.6 - x * 4.8);
    const wz = z + 0.16 * Math.sin(x * 4.9 + y * 5.4);

    // Primary cortical folds (gyri ridges)
    const f1 = Math.sin(wx * 8.2 + side * 0.4) * Math.cos(wy * 7.6 + wz * 6.8);
    const r1 = 1.0 - Math.abs(f1);

    // Secondary winding sulci
    const f2 = Math.sin(wz * 13.5 - wx * 11.2 + wy * 9.8);
    const r2 = 1.0 - Math.abs(f2);

    // Fine tertiary undulation
    const f3 = Math.cos(wx * 19.0 + wy * 17.5 - wz * 16.0);
    const r3 = 1.0 - Math.abs(f3);

    // Map so valleys dip sharply (sulci) and crests stay smoothly rounded (gyri)
    const combined = 0.56 * Math.pow(r1, 0.72) + 0.30 * Math.pow(r2, 0.85) + 0.14 * r3;
    return combined; // [0..1]
  }}

  // Build one anatomically shaped cerebral hemisphere with vertex ambient occlusion.
  function buildHemisphereGeometry(side) {{
    const geom = new THREE.SphereGeometry(1.0, {hemisphere_seg_u}, {hemisphere_seg_v});
    const pos = geom.attributes.position;
    const colors = new Float32Array(pos.count * 3);

    const deepSulcus = new THREE.Color(0x09244d);
    const midCortex = new THREE.Color(0x1f72d4);
    const crestHighlight = new THREE.Color(0x6bdcff);
    const tmpColor = new THREE.Color();

    const sulcusDepthSamples = [];
    for (let i = 0; i < pos.count; i++) {{
      let x = pos.getX(i);
      let y = pos.getY(i);
      let z = pos.getZ(i);

      // Keep hemisphere laterally offset from interhemispheric fissure
      const medial = side * x;
      if (medial < 0.0) {{
        // Flattened medial face facing longitudinal fissure
        x *= 0.20;
      }} else {{
        x *= 0.90;
      }}

      // Elongate anterior-posterior (z): fuller frontal pole, gently tapered occipital pole
      z *= 1.44;
      if (z > 0.2) {{
        // Subtle frontal lobe widening
        x *= 0.96 + 0.06 * Math.sin(Math.min(1, z / 1.44) * Math.PI);
      }} else {{
        // Gentle occipital taper
        x *= 0.94 + 0.05 * Math.cos(Math.min(1, -z / 1.44) * Math.PI * 0.6);
      }}

      // Superior parietal arch & flattened ventral base
      y *= 1.02;
      if (y < -0.18) {{
        y = -0.18 + (y + 0.18) * 0.56;
      }}

      // Distinct lateral temporal lobe bulge inferior-laterally
      if (y < 0.12 && y > -0.62 && z > -0.58 && z < 0.72 && medial > 0.0) {{
        const tz = Math.sin(((z + 0.58) / 1.30) * Math.PI);
        const ty = Math.sin(((y + 0.62) / 0.74) * Math.PI);
        x += side * 0.18 * tz * ty;
        y -= 0.07 * tz * ty;
      }}

      // Subtle Sylvian-like lateral fissure indentation above temporal lobe
      const sylvianBand = Math.exp(-Math.pow((y + 0.06 - 0.18 * z) / 0.11, 2));
      const sylvianSpan = (z > -0.35 && z < 0.85 && medial > 0.25) ? 1.0 : 0.0;
      const sylvianCarve = 0.075 * sylvianBand * sylvianSpan;

      // Apply multi-octave ridged gyri/sulci displacement along outward direction
      const ridge = ridgedGyriNoise(x, y, z, side);
      const isMedialWall = medial < 0.06;
      const foldAmp = isMedialWall ? 0.042 : 0.115;
      const disp = (ridge - 0.48) * foldAmp - sylvianCarve;

      const len = Math.sqrt(x * x + y * y + z * z) || 1.0;
      x += (x / len) * disp;
      y += (y / len) * disp;
      z += (z / len) * disp;

      // Offset left/right hemisphere symmetrically leaving visible midline fissure
      x += side * 0.24;
      y += 0.16;

      pos.setXYZ(i, x, y, z);
      sulcusDepthSamples.push(Math.max(0, Math.min(1, ridge - sylvianCarve * 3.0)));
    }}

    // Vertex ambient occlusion: recessed sulci dark navy, raised gyri luminous cyan-blue
    for (let i = 0; i < pos.count; i++) {{
      const v = sulcusDepthSamples[i];
      if (v < 0.48) {{
        tmpColor.lerpColors(deepSulcus, midCortex, v / 0.48);
      }} else {{
        tmpColor.lerpColors(midCortex, crestHighlight, (v - 0.48) / 0.52);
      }}
      colors[i * 3] = tmpColor.r;
      colors[i * 3 + 1] = tmpColor.g;
      colors[i * 3 + 2] = tmpColor.b;
    }}
    geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geom.computeVertexNormals();
    return geom;
  }}

  // Build Fresnel cyan glow shader material (subtle futuristic silhouette aura)
  function createFresnelMaterial(colorHex, intensity, power) {{
    return new THREE.ShaderMaterial({{
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      uniforms: {{
        uColor: {{ value: new THREE.Color(colorHex) }},
        uIntensity: {{ value: intensity }},
        uPower: {{ value: power }},
      }},
      vertexShader: `
        varying vec3 vNormal;
        varying vec3 vViewDir;
        void main() {{
          vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
          vNormal = normalize(normalMatrix * normal);
          vViewDir = normalize(-mvPos.xyz);
          gl_Position = projectionMatrix * mvPos;
        }}
      `,
      fragmentShader: `
        uniform vec3 uColor;
        uniform float uIntensity;
        uniform float uPower;
        varying vec3 vNormal;
        varying vec3 vViewDir;
        void main() {{
          float fresnel = pow(1.0 - max(0.0, dot(vNormal, vViewDir)), uPower);
          gl_FragColor = vec4(uColor, fresnel * uIntensity);
        }}
      `,
    }});
  }}

  const cortexMat = new THREE.MeshStandardMaterial({{
    vertexColors: true,
    roughness: 0.42,
    metalness: 0.14,
    transparent: true,
    opacity: {0.45 if marker_cfg is not None else 0.94},
    depthWrite: {"false" if marker_cfg is not None else "true"},
    side: THREE.FrontSide,
    emissive: new THREE.Color(0x06234a),
    emissiveIntensity: 0.35,
  }});

  const rimMat = createFresnelMaterial(0x00d9ff, 0.52, 2.7);
  const wireMat = new THREE.MeshBasicMaterial({{
    color: 0x3ec6ff,
    wireframe: true,
    transparent: true,
    opacity: 0.045,
  }});

  const pathwayAnchorPoints = [];

  for (const side of [-1, 1]) {{
    const hemiGeo = buildHemisphereGeometry(side);
    const hemiMesh = new THREE.Mesh(hemiGeo, cortexMat);
    brainGroup.add(hemiMesh);

    // Subtle rim glow shell
    const glowMesh = new THREE.Mesh(hemiGeo, rimMat);
    glowMesh.scale.setScalar(1.012);
    brainGroup.add(glowMesh);

    // Very subtle wireframe emphasis along gyri
    const wireMesh = new THREE.Mesh(hemiGeo, wireMat);
    wireMesh.scale.setScalar(1.003);
    brainGroup.add(wireMesh);

    // Sample surface landmarks for neural pathway arcs
    const pAttr = hemiGeo.attributes.position;
    for (let k = 0; k < 28; k++) {{
      const idx = Math.floor(rand() * pAttr.count);
      const px = pAttr.getX(idx);
      const py = pAttr.getY(idx);
      const pz = pAttr.getZ(idx);
      if (py > -0.15) {{
        pathwayAnchorPoints.push(new THREE.Vector3(px * 0.95, py * 0.95, pz * 0.95));
      }}
    }}
  }}

  // Cerebellum: dual posterior-inferior lobes with fine horizontal folia ridges
  function buildCerebellumLobe(side) {{
    const geo = new THREE.SphereGeometry(0.46, {cerebellum_seg}, {cerebellum_seg});
    const pos = geo.attributes.position;
    const cols = new Float32Array(pos.count * 3);
    const cLow = new THREE.Color(0x07264d);
    const cHigh = new THREE.Color(0x31b8eb);
    const tmp = new THREE.Color();

    for (let i = 0; i < pos.count; i++) {{
      let x = pos.getX(i) * 1.16;
      let y = pos.getY(i) * 0.72;
      let z = pos.getZ(i) * 0.88;
      // Distinct horizontal cerebellar folia
      const folia = Math.sin(y * 42.0 + Math.abs(x) * 3.5);
      const ridge = 0.5 + 0.5 * folia;
      const disp = (ridge - 0.5) * 0.036;
      const len = Math.sqrt(x * x + y * y + z * z) || 1.0;
      x += (x / len) * disp;
      y += (y / len) * disp;
      z += (z / len) * disp;

      pos.setXYZ(i, x + side * 0.36, y - 0.54, z - 0.80);
      tmp.lerpColors(cLow, cHigh, ridge);
      cols[i * 3] = tmp.r;
      cols[i * 3 + 1] = tmp.g;
      cols[i * 3 + 2] = tmp.b;
    }}
    geo.setAttribute("color", new THREE.BufferAttribute(cols, 3));
    geo.computeVertexNormals();
    return geo;
  }}

  const cerebMat = new THREE.MeshStandardMaterial({{
    vertexColors: true,
    roughness: 0.48,
    metalness: 0.12,
    emissive: new THREE.Color(0x05284c),
    emissiveIntensity: 0.30,
  }});
  for (const side of [-1, 1]) {{
    const cGeo = buildCerebellumLobe(side);
    brainGroup.add(new THREE.Mesh(cGeo, cerebMat));
    const cGlow = new THREE.Mesh(cGeo, createFresnelMaterial(0x00d9ff, 0.34, 3.0));
    cGlow.scale.setScalar(1.015);
    brainGroup.add(cGlow);
  }}

  // Compact brainstem (rounded pons transitioning cleanly into tapered medulla)
  const stemProfile = [
    new THREE.Vector2(0.11, -1.32),
    new THREE.Vector2(0.14, -1.10),
    new THREE.Vector2(0.19, -0.84),
    new THREE.Vector2(0.24, -0.62), // Pons bulge
    new THREE.Vector2(0.22, -0.42),
    new THREE.Vector2(0.26, -0.22),
  ];
  const stemGeo = new THREE.LatheGeometry(stemProfile, 26);
  const stemMat = new THREE.MeshStandardMaterial({{
    color: 0x2068b8,
    roughness: 0.52,
    metalness: 0.12,
    emissive: new THREE.Color(0x072447),
    emissiveIntensity: 0.28,
  }});
  const stemMesh = new THREE.Mesh(stemGeo, stemMat);
  stemMesh.position.set(0.0, 0.0, -0.34);
  stemMesh.rotation.x = 0.20;
  brainGroup.add(stemMesh);

  // Subtle glowing neural pathway arcs & animated pulse sparks
  const pathways = [];
  const sparkPositions = new Float32Array({pathway_count} * 3);
  const lineMat = new THREE.LineBasicMaterial({{
    color: 0x24d2ff,
    transparent: true,
    opacity: 0.32,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  }});

  if (pathwayAnchorPoints.length >= 2) {{
    for (let i = 0; i < {pathway_count}; i++) {{
      const pA = pathwayAnchorPoints[i % pathwayAnchorPoints.length];
      let pB = pathwayAnchorPoints[Math.floor(rand() * pathwayAnchorPoints.length)];
      if (pA.distanceTo(pB) < 0.65) {{
        pB = pathwayAnchorPoints[(i + 7) % pathwayAnchorPoints.length];
      }}
      const mid = new THREE.Vector3().addVectors(pA, pB).multiplyScalar(0.5);
      // Slight inward arch through white-matter / callosal core
      mid.multiplyScalar(0.76);
      mid.y += 0.14;
      const curve = new THREE.QuadraticBezierCurve3(pA, mid, pB);
      const pts = curve.getPoints(18);
      const arcGeo = new THREE.BufferGeometry().setFromPoints(pts);
      brainGroup.add(new THREE.Line(arcGeo, lineMat));
      pathways.push({{ curve, speed: 0.18 + rand() * 0.26, offset: rand() }});
    }}
  }}

  const sparkGeo = new THREE.BufferGeometry();
  sparkGeo.setAttribute("position", new THREE.BufferAttribute(sparkPositions, 3));
  const sparkMat = new THREE.PointsMaterial({{
    color: 0xcff8ff,
    size: 0.095,
    transparent: true,
    opacity: 0.95,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  }});
  const sparks = new THREE.Points(sparkGeo, sparkMat);
  brainGroup.add(sparks);

  // Subtle ambient background neural dust particles
  const ambPositions = new Float32Array({ambient_count} * 3);
  for (let i = 0; i < {ambient_count}; i++) {{
    const r = 2.6 + rand() * 2.2;
    const theta = rand() * Math.PI * 2;
    const phi = Math.acos(2 * rand() - 1);
    ambPositions[i * 3] = r * Math.sin(phi) * Math.cos(theta);
    ambPositions[i * 3 + 1] = r * Math.cos(phi) * 0.78;
    ambPositions[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta);
  }}
  const ambGeo = new THREE.BufferGeometry();
  ambGeo.setAttribute("position", new THREE.BufferAttribute(ambPositions, 3));
  const ambMat = new THREE.PointsMaterial({{
    color: 0x5cc9ff,
    size: 0.036,
    transparent: true,
    opacity: 0.35,
    depthWrite: false,
  }});
  const ambPoints = new THREE.Points(ambGeo, ambMat);
  scene.add(ambPoints);

  // Subtle holographic reference base ring underneath the brain
  const ringGeo = new THREE.RingGeometry(1.52, 1.56, 72);
  const ringMat = new THREE.MeshBasicMaterial({{
    color: 0x00cfff,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.16,
    depthWrite: false,
  }});
  const baseRing = new THREE.Mesh(ringGeo, ringMat);
  baseRing.rotation.x = -Math.PI / 2;
  baseRing.position.y = {ring_y_offset};
  scene.add(baseRing);

  // Vertical centering (raised slightly on frameless landing background)
  brainGroup.position.y = {brain_y_offset};
{marker_js}

  // Spherical orbit camera state with smooth damping & view presets
  const DEFAULT_AZ = -0.62;
  const DEFAULT_EL = {default_el};
  const DEFAULT_DIST = {default_distance};
  const MIN_DIST = 3.3;
  const MAX_DIST = 10.5;

  let az = DEFAULT_AZ, el = DEFAULT_EL, dist = DEFAULT_DIST;
  let targetAz = DEFAULT_AZ, targetEl = DEFAULT_EL, targetDist = DEFAULT_DIST;
  let autoRotate = true;
  let dragging = false;
  let lastX = 0, lastY = 0;

  function applyCamera() {{
    const cosEl = Math.cos(el);
    camera.position.set(
      dist * cosEl * Math.sin(az),
      dist * Math.sin(el),
      dist * cosEl * Math.cos(az)
    );
    camera.lookAt(0, 0, 0);
  }}
  applyCamera();

  function setPreset(name) {{
    if (name === "front") {{
      targetAz = 0.0;
      targetEl = 0.06;
      targetDist = DEFAULT_DIST;
      autoRotate = false;
    }} else if (name === "side") {{
      targetAz = Math.PI * 0.5;
      targetEl = 0.06;
      targetDist = DEFAULT_DIST;
      autoRotate = false;
    }} else if (name === "top") {{
      targetAz = 0.0;
      targetEl = 1.46; // Near-zenith avoids pole gimbal flip
      targetDist = DEFAULT_DIST * 1.05;
      autoRotate = false;
    }} else {{
      targetAz = DEFAULT_AZ;
      targetEl = DEFAULT_EL;
      targetDist = DEFAULT_DIST;
      autoRotate = true;
    }}
    updateToolbarButtons(name);
  }}

  const btnAuto = document.getElementById("btnAuto");
  function updateToolbarButtons(activeView) {{
    shell.querySelectorAll("[data-view]").forEach(b => {{
      b.classList.toggle("active", b.getAttribute("data-view") === activeView);
    }});
    if (btnAuto) {{
      btnAuto.classList.toggle("active", autoRotate);
    }}
  }}

  shell.querySelectorAll("[data-view]").forEach(btn => {{
    btn.addEventListener("click", () => setPreset(btn.getAttribute("data-view")));
  }});
  const btnZoomIn = document.getElementById("btnZoomIn");
  if (btnZoomIn) {{
    btnZoomIn.addEventListener("click", () => {{
      targetDist = Math.max(MIN_DIST, targetDist - 0.65);
    }});
  }}
  const btnZoomOut = document.getElementById("btnZoomOut");
  if (btnZoomOut) {{
    btnZoomOut.addEventListener("click", () => {{
      targetDist = Math.min(MAX_DIST, targetDist + 0.65);
    }});
  }}
  if (btnAuto) {{
    btnAuto.addEventListener("click", () => {{
      autoRotate = !autoRotate;
      updateToolbarButtons(null);
    }});
  }}
  const btnReset = document.getElementById("btnReset");
  if (btnReset) {{
    btnReset.addEventListener("click", () => setPreset("reset"));
  }}

  // Pointer drag-to-rotate
  const dom = renderer.domElement;
  dom.addEventListener("pointerdown", e => {{
    dragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
    dom.setPointerCapture(e.pointerId);
    shell.querySelectorAll("[data-view]").forEach(b => b.classList.remove("active"));
  }});
  dom.addEventListener("pointermove", e => {{
    if (!dragging) return;
    targetAz -= (e.clientX - lastX) * 0.009;
    targetEl = Math.max(-1.45, Math.min(1.48, targetEl + (e.clientY - lastY) * 0.007));
    lastX = e.clientX;
    lastY = e.clientY;
  }});
  dom.addEventListener("pointerup", () => {{ dragging = false; }});
  dom.addEventListener("pointercancel", () => {{ dragging = false; }});

  // Mouse wheel zoom
  dom.addEventListener("wheel", e => {{
    e.preventDefault();
    targetDist = Math.max(MIN_DIST, Math.min(MAX_DIST, targetDist + e.deltaY * 0.0032));
  }}, {{ passive: false }});

  // Responsive resizing
  function handleResize() {{
    const w = mount.clientWidth || 400;
    const h = Math.max(1, mount.clientHeight || 340);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
    renderer.render(scene, camera);
  }}
  if ("ResizeObserver" in window) {{
    new ResizeObserver(handleResize).observe(mount);
  }} else {{
    window.addEventListener("resize", handleResize);
  }}

  // Respect the user's prefers-reduced-motion accessibility setting.
  const reducedMotionQuery = window.matchMedia
    ? window.matchMedia("(prefers-reduced-motion: reduce)")
    : null;
  let prefersReducedMotion = reducedMotionQuery ? reducedMotionQuery.matches : false;
  if (prefersReducedMotion) {{
    autoRotate = false;
    updateToolbarButtons(null);
  }}
  if (reducedMotionQuery) {{
    const onMotionChange = (ev) => {{
      prefersReducedMotion = !!ev.matches;
      if (prefersReducedMotion) {{
        autoRotate = false;
        updateToolbarButtons(null);
        renderer.render(scene, camera);
      }} else {{
        lastTick = performance.now();
      }}
    }};
    if (reducedMotionQuery.addEventListener) {{
      reducedMotionQuery.addEventListener("change", onMotionChange);
    }} else if (reducedMotionQuery.addListener) {{
      reducedMotionQuery.addListener(onMotionChange);
    }}
  }}

  // Pause rendering when browser tab is hidden or scrolled off-screen.
  let tabActive = !document.hidden;
  let inViewport = true;
  let isVisible = tabActive && inViewport;
  let lastTick = performance.now();
  let lastFrame = 0;

  function syncVisibility() {{
    const nowVisible = tabActive && inViewport;
    if (nowVisible && !isVisible) {{
      // Reset frame clock on resume to prevent any sudden jump.
      lastTick = performance.now();
      lastFrame = 0;
    }}
    isVisible = nowVisible;
  }}

  document.addEventListener("visibilitychange", () => {{
    tabActive = !document.hidden;
    syncVisibility();
  }});
  if ("IntersectionObserver" in window) {{
    new IntersectionObserver(entries => {{
      const entry = entries[0];
      inViewport = entry ? entry.isIntersecting : true;
      syncVisibility();
    }}, {{ threshold: 0.05 }}).observe(shell);
  }}

  // Throttled animation loop (~30 FPS) with clamped delta-time for smooth, jump-free motion.
  const FRAME_INTERVAL_MS = 33;
  const ROTATE_RAD_PER_SEC = 0.22; // Gentle continuous rotation around vertical axis
  let animTime = 0;
  const tmpPt = new THREE.Vector3();

  function animate(now) {{
    requestAnimationFrame(animate);
    if (!isVisible || now - lastFrame < FRAME_INTERVAL_MS) return;
    lastFrame = now;

    // Clamp dt so browser throttling or tab switches never cause sudden jumps.
    const dt = Math.min(0.1, Math.max(0.0, (now - lastTick) * 0.001));
    lastTick = now;

    if (!prefersReducedMotion) {{
      animTime += dt;
      if (autoRotate && !dragging) {{
        targetAz += ROTATE_RAD_PER_SEC * dt;
      }}
    }}

    // Smooth camera damping (still responds to drag/zoom/presets under reduced motion).
    const camLerp = prefersReducedMotion ? 0.35 : 0.12;
    const distLerp = prefersReducedMotion ? 0.35 : 0.14;
    az += (targetAz - az) * camLerp;
    el += (targetEl - el) * camLerp;
    dist += (targetDist - dist) * distLerp;
    applyCamera();

    if (!prefersReducedMotion) {{
      // Gentle living pulse on brain & subtle drift on surrounding cyan neural particles.
      const scalePulse = 1.0 + 0.007 * Math.sin(animTime * 1.25);
      brainGroup.scale.setScalar(scalePulse);
      ambPoints.rotation.y = animTime * 0.045;
      ambPoints.rotation.x = Math.sin(animTime * 0.28) * 0.035;
      ambPoints.position.y = Math.sin(animTime * 0.50) * 0.06;
      if (markerHalo && markerCore) {{
        const haloPulse = 1.0 + 0.16 * Math.sin(animTime * 3.0);
        markerHalo.scale.setScalar(haloPulse);
        markerHalo.material.opacity = 0.22 + 0.14 * (0.5 + 0.5 * Math.sin(animTime * 3.0));
        markerCore.material.emissiveIntensity = 0.68 + 0.26 * (0.5 + 0.5 * Math.sin(animTime * 3.0));
      }}

      // Advance neural synaptic pulses smoothly along curved pathways.
      for (let i = 0; i < pathways.length; i++) {{
        const pw = pathways[i];
        const u = (animTime * pw.speed + pw.offset) % 1.0;
        pw.curve.getPoint(u, tmpPt);
        sparkPositions[i * 3] = tmpPt.x;
        sparkPositions[i * 3 + 1] = tmpPt.y;
        sparkPositions[i * 3 + 2] = tmpPt.z;
      }}
      sparkGeo.attributes.position.needsUpdate = true;
    }}

    renderer.render(scene, camera);
  }}

  renderer.render(scene, camera);
  requestAnimationFrame(animate);
}})();
</script>
</body>
</html>"""


def build_brain_3d_html(
    height: int = 430,
    compact: bool = False,
    show_caption: bool = True,
    predicted_class: str | None = None,
    frameless: bool = False,
    embed_inline: bool = False,
) -> str:
    """Return cached offline Three.js WebGL 3D brain HTML.

    By default references the locally served ``/app/static/three.min.js`` asset
    (backed by ``assets/three.min.js``) so repeated iframe ``srcdoc`` payloads
    stay ~26 KB instead of embedding the 651 KB Three.js bundle every time.
    """
    mtime = THREE_JS_PATH.stat().st_mtime if THREE_JS_PATH.is_file() else 0.0
    marker_key = "" if frameless else _normalize_marker_key(predicted_class)
    return _build_brain_3d_html_cached(
        height, compact, show_caption, mtime, marker_key, frameless, embed_inline
    )


def render_brain_3d(
    height: int = 430,
    compact: bool = False,
    show_caption: bool = True,
    predicted_class: str | None = None,
) -> None:
    """Embed the offline interactive Three.js 3D brain widget in Streamlit."""
    html = build_brain_3d_html(
        height=height,
        compact=compact,
        show_caption=show_caption,
        predicted_class=predicted_class,
        frameless=False,
    )
    components.html(html, height=height, scrolling=False)


def render_landing_brain_bg(height: int = 900) -> None:
    """Embed the frameless full-screen glowing 3D rotating brain background."""
    html = build_brain_3d_html(
        height=height,
        compact=False,
        show_caption=False,
        predicted_class=None,
        frameless=True,
    )
    components.html(html, height=height, scrolling=False)
