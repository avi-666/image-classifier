# OmniVision AI — Universal Image Identifier & Smart Assistant

## 1. Project Introduction

**OmniVision AI** is a state-of-the-art Deep Learning visual intelligence system capable of identifying **any real-world object** from an uploaded photo. It spans over 1,000 distinct real-world categories across animals, foods, gadgets, vehicles, apparel, furniture, and packaging, while automatically providing smart domain categorization, actionable handling instructions, and recycling bin guidance.

The system features an interactive, modern Streamlit web application powered by high-performance FastAPI backends with integrated Grad-CAM visual explainability.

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

The Streamlit web dashboard (`dashboard/app.py`) provides an intuitive, modern, and user-centric experience:

- 🌿 **Modern EcoSort Hero Header:** Clean gradient banner displaying badges for all 6 categories (Cardboard, Glass, Metal, Paper, Plastic, Trash).
- 📁 **Drag-and-Drop Image Uploader:** Supports JPG, PNG, and WEBP with a strict 10MB limit and safe input validation.
- 🎯 **Intuitive Result Presentation (Clean Cards, No Complex Charts):**
  - **Detected Item Badge:** Large category icon and clean title with deep learning categorization.
  - **Match Accuracy Pill:** Color-coded status badge (🟢 High $\ge 75\%$, 🟡 Moderate $50\% - 74\%$, 🔴 Low $< 50\%$).
  - 🗑️ **Target Disposal Bin Guide:** Explicit bin recommendations (Blue for Paper/Cardboard, Green for Glass, Yellow for Plastics/Metals, Black for Trash).
  - ✅ **Actionable Handling Steps:** Practical instructions (e.g., flatten boxes, rinse cans, remove caps).
  - 💡 **Environmental Impact Fact:** Educational eco-facts for every material.
  - 🏷️ **Alternative Class Chips:** Sleek, compact pill badges for secondary predictions replacing clunky bar charts.
- 🔍 **Explainable AI (Grad-CAM):** Interactive toggle switch (`Reveal AI Focus Heatmap`) rendering original image alongside the heat-map overlay to show where the AI focused.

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
