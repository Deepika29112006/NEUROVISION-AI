# NEUROVISION AI – AI-Powered Brain MRI Review Assistant

An AI-assisted brain MRI review prototype built with Python, Streamlit, TensorFlow/Keras, OpenCV, Plotly, Grad-CAM, and ReportLab.

> **Medical Disclaimer:** NEUROVISION AI is a preliminary review and educational prototype only. It is **not** a medical device, does **not** confirm medical diagnoses, and must **not** replace evaluation by a qualified radiologist or healthcare professional.

## Project Status

**Phase 1 – Project Initialization (Complete, awaiting approval)**

- Modular folder structure and initial source scaffolding are in place.
- No AI model has been trained yet.
- No external MRI dataset has been downloaded.
- No fake predictions, synthetic heatmaps, or fake medical reports are generated.
- All dataset handling will rely on the **official hackathon-provided dataset** without assuming slice-level annotations or radiologist reports exist.

## Project Structure

```text
NEUROVISION-AI/
├── dataset/            # Official hackathon-provided MRI dataset (git-ignored)
├── models/             # Saved TensorFlow/Keras model files (git-ignored)
├── components/         # Reusable Streamlit UI components
│   └── __init__.py
├── assets/             # Static assets (logos, icons, styling)
├── reports/            # Generated preliminary PDF review reports (git-ignored)
├── screenshots/        # Application screenshots for docs/demos
├── tests/              # Automated unit and integration tests
│   └── __init__.py
├── app.py              # Main Streamlit application entry point
├── model.py            # AI model loading and prediction interface
├── preprocessing.py    # MRI image loading and preprocessing interface
├── heatmap.py          # Grad-CAM explainability visualization interface
├── evaluation.py       # Model evaluation metrics and charts interface
├── report.py           # Preliminary PDF report generation interface
├── requirements.txt    # Python project dependencies
├── README.md           # Project overview and Windows setup instructions
└── .gitignore          # Files and directories excluded from Git
```

## Windows Setup Instructions

### 1. Create a Virtual Environment

Open **PowerShell** inside the `NEUROVISION-AI` project folder and run:

```powershell
py -m venv .venv
```

*(Note: This machine has Python 3.10.11 available via the `py` launcher. If `python` is on your `PATH`, `python -m venv .venv` also works.)*

### 2. Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If you prefer **Command Prompt (cmd.exe)**:

```cmd
.venv\Scripts\activate.bat
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the Application

```powershell
streamlit run app.py
```

The Streamlit app will open in your default web browser (typically at `http://localhost:8501`).

## Notes for Later Phases

- Place the official hackathon dataset inside `dataset/` before Phase 2.
- Trained `.keras` or `.h5` models will be stored in `models/`.
- Generated preliminary PDF summaries will be saved to `reports/`.
