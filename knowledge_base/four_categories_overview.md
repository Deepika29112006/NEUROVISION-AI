# Four Supported Brain MRI Categories

NEUROVISION AI performs image-level classification across four categories derived from the official Mars Shot X hackathon dataset. These descriptions provide general educational background only and must never be used to diagnose an individual scan.

## Glioma
Gliomas are a broad group of primary central nervous system tumours arising from glial support cells (such as astrocytes, oligodendrocytes, or ependymal cells). On MRI, appearances vary widely depending on tumour subtype and grade, ranging from relatively homogeneous lesions to heterogeneous masses with surrounding edema or contrast enhancement. Definitive diagnosis and grading require specialist radiology review and, when clinically indicated, histopathological evaluation.

## Meningioma
Meningiomas are tumours that arise from the meninges, the protective membranes surrounding the brain and spinal cord. They are typically extra-axial (located outside the brain parenchyma) and often appear well-circumscribed with homogeneous contrast enhancement on T1-CE MRI. Many meningiomas are benign and slow-growing, though management depends on symptoms, size, location, and radiologist/neurosurgical assessment.

## No Tumor
In this dataset, the **No Tumor** category represents brain MRI images labelled as showing no tumour in the image-level folder annotation. A model prediction of "No Tumor" does not guarantee the absence of a tumour or exclude other neurological findings such as ischemia, demyelination, hemorrhage, infection, subtle lesions, or imaging artifacts.

## Pituitary
The pituitary category in this dataset represents MRI scans associated with pituitary-region tumours, most commonly pituitary adenomas located within or near the sella turcica at the base of the brain. Midline sagittal and coronal views are typically important when evaluating the pituitary region. Because the pituitary gland is small and close to the optic chiasm and cavernous sinuses, formal specialist imaging review is essential.

## Important Distinction
Folder labels in the hackathon dataset are **image-level categories**, not confirmed clinical diagnoses, tumour grades, or slice-level annotations. A single image prediction can never determine treatment or replace a qualified radiologist.
