# AI-Based Smart Image Classification System

## 1. Project Introduction

The AI-Based Smart Image Classification System is a machine learning project that automatically identifies and classifies uploaded images into different categories using a trained deep learning model.

The system provides predictions through a user-friendly Streamlit dashboard connected to a FastAPI backend.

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

## 9. Results and Output

The system allows users to upload images and receive predictions from the trained model.

The dashboard displays:

- Uploaded image.
- Predicted image category.
- Model confidence percentage.
- Top 3 prediction results.
- Confidence comparison chart.

## 10. API Testing

The FastAPI application was tested using Swagger UI.

### Test 1: GET /

- Purpose: Check API availability.
- Result: Successful response.
- Status Code: 200 OK.
- Model Loaded: True.

### Test 2: POST /predict

- Purpose: Upload an image and receive a prediction.
- Input: Image file.
- Result: Successful prediction response.
- Status Code: 200 OK.
- Dummy Mode: False.

The API successfully uses the trained model for image predictions.

## 11. Future Improvements

- Improve model prediction accuracy.
- Add more image categories.
- Increase dataset size.
- Improve dashboard design.
- Optimize model performance.
- Deploy the application online.

## 12. Conclusion

The AI-Based Smart Image Classification System demonstrates how Artificial Intelligence and Deep Learning can be used to classify images automatically.

The project integrates TensorFlow, FastAPI, and Streamlit to provide an interactive image classification application.
git status