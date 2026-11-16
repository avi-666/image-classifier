# image-classifier
AI-Based Smart Prediction System - Image Classification
AI-Based Smart Prediction System – Image Classification

1. Project Introduction

The AI-Based Smart Prediction System is an image classification project that uses Artificial Intelligence and Machine Learning techniques to identify and classify images into different categories.

The system allows users to upload images and get predicted results through an interactive dashboard.

2. Problem Statement

Identifying and classifying images manually can be time-consuming and difficult when dealing with large numbers of images.

This project aims to develop an automated image classification system that can analyze uploaded images and predict their categories accurately.

3. Project Objective

- To develop an AI-based image classification system.
- To classify images automatically.
- To provide predictions through a user-friendly dashboard.
- To test the system using different images.
## 3. Dataset Information

The dataset contains images used for training and testing the image classification system.

Dataset Details:
- Dataset Type: Image Dataset
- Data Format: Images
- Purpose: Image Classification
- Categories: Based on the available dataset.
- Usage: Training, Validation and Testing.
5. Project Folder Structure

image-classifier/
│
├── api/
├── dashboard/
├── docs/
├── models/
├── notebooks/
├── src/
├── venv/
│
├── .gitignore
├── README.md
└── requirements.txt
## 6. Installation and Setup Steps

Follow these steps to install and run the project:

1. Install Python on your system.
2. Clone the project repository.
3. Open the project folder in VS Code.
4. Create a virtual environment.
5. Activate the virtual environment.
6. Install the required dependencies using:

   pip install -r requirements.txt
   ## 7. Results and Output

The system allows users to upload images and get predicted results.

The output includes:
- Uploaded image.
- Predicted image category.
- Prediction result displayed on the dashboard.
## 8. Future Improvements

- Improve image classification accuracy.
- Add more image categories.
- Improve the user interface.
- Support more image formats.
- Make the system faster and more efficient.
API Testing

The Image Classifier API was tested using FastAPI Swagger UI.

Test 1: GET /

- Purpose: Check whether the API is running.
- Result: Successful response.
- Status Code: 200 OK.

Test 2: POST /predict

- Purpose: Test image upload and prediction response.
- Input: bottle.jpg
- Result: Successful response.
- Status Code: 200 OK.
- Dummy Mode: True.

Note: The model file was not available during testing, so the API returned a dummy prediction.

