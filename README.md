# Photo Identifier — Smart Object & Material Sorting App

## 1. Project Introduction

**Photo Identifier** is a visual recognition web application designed to identify **everyday objects, food, pets, electronics, packaging, and materials** from a single photo. Built on a 1,000-class MobileNetV2 vision engine paired with our trained 6-class recycling model (`best_model.keras`), it turns an uploaded or camera-captured photo into plain-language guidance on what the item is and how to handle or recycle it.

The app uses a clean, accessible Streamlit interface with dual light/dark theming (`.streamlit/config.toml`), backed by FastAPI and optional Grad-CAM visual attention overlays.

## 2. Problem Statement

Manually identifying and classifying images can be time-consuming, especially when working with large datasets.

This project aims to automate image classification and provide quick prediction results using Artificial Intelligence and Machine Learning techniques.

## 3. Project Objectives

- To develop an AI-based image classification system.
- To classify images automatically using a trained model.
- To provide predictions through an interactive dashboard.
- To display prediction confidence and top 3 results.
- To connect the machine learning model with a FastAPI backend.

## 4. Dataset Information

The project uses an image dataset for training, validation, and testing.

The model classifies images into six categories:

- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash

## 5. Technologies Used

- Python
- TensorFlow
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- FastAPI
- Streamlit
- Pillow
- HTTPX

## 6. Project Folder Structure

```text
image-classifier/
│
├── api/
├── dashboard/
├── data/
├── docs/
├── models/
├── notebooks/
├── src/
│
├── .gitignore
├── README.md
├── requirements.txt
├── show_results.py
├── confusion_matrix.png
└── model_accuracy.png
```

## 7. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/avi-666/image-classifier.git
```

### Step 2: Open Project Folder

```bash
cd image-classifier
```

### Step 3: Create Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate Virtual Environment (Windows)

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

## 8. Running the Project

The project uses FastAPI for the backend and Streamlit for the dashboard.

### Step 1: Start FastAPI Server

Open the first terminal and run:

```bash
python -m uvicorn api.main:app --reload
```

API URL:

```text
http://127.0.0.1:8000
```

### Step 2: Open API Documentation

```text
http://127.0.0.1:8000/docs
```

### Step 3: Start Streamlit Dashboard

Open a second terminal and run:

```bash
python -m streamlit run dashboard/app.py
```

Dashboard URL:

```text
http://localhost:8501
```

## 9. Model Architecture & Performance

We evaluated multiple architectures on the 6-class dataset:

| Model Architecture | Validation Accuracy | Test Accuracy | Status |
|---|---|---|---|
| Baseline Custom CNN | 58.20% | 56.51% | Benchmark |
| EfficientNetB0 (Transfer Learning) | 82.10% | 83.85% | Candidate |
| **MobileNetV2 (Transfer Learning)** | **84.50%** | **83.85%** | **Production (`best_model.keras`)** |

- **Inference Speed:** < 1 second per image (optimized with in-memory model caching).
- **Explainability:** Grad-CAM attention maps highlighting class-discriminative regions in the feature maps (`out_relu`).

---

## 10. Dashboard Features

The Streamlit web app (`dashboard/app.py`) uses native theming (`.streamlit/config.toml`) and plain-language UI design:

- **Upload or Camera Capture:** Segmented control to switch smoothly between dragging/browsing a photo file (JPG, PNG, WEBP up to 10 MB) or snapping one with the camera.
- **Light & Dark Theme Support:** Adaptive neutral palette (`Plus Jakarta Sans` typography, high-contrast surfaces, crisp borders) supporting both light and dark modes natively.
- **Clear, Plain-Language Results:**
  - **Confidence & Category Badges:** Native badges (`Strong match`, `Likely match`, `Best guess`) alongside the detected category group.
  - **Where It Goes & What To Do:** Direct, human-friendly guidance (e.g., compost, dry recycling, e-waste drop-off, or care notes for living pets) without cluttered charts.
  - **Close Alternatives:** Subtle badges for secondary visual matches when relevant.
- **Lazy Attention Map (`See which parts of the photo stood out`):** Expandable Grad-CAM visual inspection panel that highlights influential shapes and textures only when opened.

---

## 11. API Endpoints

The FastAPI backend (`api/main.py`) exposes three primary endpoints:

### 1. `GET /`
- **Purpose:** Health check and model readiness status.
- **Response:**
  ```json
  {
    "message": "Image Classifier API is running",
    "model_loaded": true,
    "classes": ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
  }
  ```

### 2. `POST /predict`
- **Purpose:** Classify an uploaded image.
- **Input:** Multipart form-data image file (max 10MB).
- **Response:**
  ```json
  {
    "prediction": "plastic",
    "confidence": 0.942,
    "top3": [
      {"class": "plastic", "confidence": 0.942},
      {"class": "glass", "confidence": 0.038},
      {"class": "metal", "confidence": 0.012}
    ],
    "dummy_mode": false
  }
  ```

### 3. `POST /explain`
- **Purpose:** Generate Grad-CAM heat-map overlay for explainability.
- **Input:** Multipart form-data image file (max 10MB).
- **Response:**
  ```json
  {
    "prediction": "plastic",
    "confidence": 0.942,
    "heatmap_base64": "<base64_encoded_png>"
  }
  ```

---

## 12. Team Roles & Contributions

- **Avi (Team Lead):** FastAPI backend development, API endpoints (`/predict`, `/explain`), deployment configurations (Render & Hugging Face), and project integration.
- **Vansh:** Deep Learning model training (MobileNetV2), hyperparameter tuning, model evaluation, and Grad-CAM explainability module.
- **Bhumi:** Streamlit dashboard UI design, modern upload box, result cards, recycling tips, and color-coded confidence indicators.
- **Sakshi:** Dataset collection, preprocessing & augmentation pipeline, file size limit validation (10MB), and robust error handling.
- **Sadhna:** Project documentation, technical reporting, presentation slides, and demo video coordination.

---

## 13. Conclusion

The AI-Based Smart Image Classification System successfully combines Deep Learning (MobileNetV2, Grad-CAM), robust backend engineering (FastAPI), and an intuitive frontend (Streamlit) to provide accurate, transparent, and eco-friendly waste sorting assistance.
