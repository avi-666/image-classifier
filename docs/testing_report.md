# Testing Report

## Project Name
AI-Based Smart Prediction System – Image Classification

## 1. Introduction
The project was tested using the trained image classification model through the Streamlit dashboard and FastAPI.

The model classifies images into six categories:
- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash

## 2. Model Testing
- Model File: best_model.keras
- Model Loading: Successful
- Actual Model Prediction: Successful
- Dummy Mode: False

## 3. Dashboard Testing

Images from all six categories were uploaded through the Streamlit dashboard.

### Test Results

| Category | Prediction | Confidence | Status |
|---|---|---|---|
| Cardboard | Cardboard | 98.256% | PASS |
| Glass | Glass | 63.551% | PASS |
| Metal (Image 1) | Cardboard | 40.345% | FAIL |
| Metal (Image 2) | Metal | 94.572% | PASS |
| Paper | Paper | Not recorded | PASS |
| Plastic | Plastic | 97.09% | PASS |
| Trash (Image 1) | Metal | 72.327% | FAIL |
| Trash (Successful image) | Trash | 61.939% | PASS |

Note: Three additional Trash images were reported as rejected during testing. Their individual prediction details were not recorded.

## 4. Top 3 Predictions

The dashboard successfully displayed the Top 3 predictions with confidence scores for tested images.

## 5. API Testing

### Test Case 1: Home API
- Endpoint: GET /
- Status Code: 200 OK
- Result: Image Classifier API is running.
- Model Loaded: True
- Status: Passed

### Test Case 2: Image Prediction API
- Endpoint: POST /predict
- Input File: bottle.jpg
- Status Code: 200 OK
- Predicted Class: Plastic
- Confidence: 97.09%
- Dummy Mode: False
- Status: Passed

### Top 3 API Predictions
1. Plastic – 97.09%
2. Glass – 1.27%
3. Trash – 0.76%

## 6. Testing Observations

- The dashboard successfully accepted image uploads.
- The trained model generated actual predictions.
- Confidence scores were displayed.
- Top 3 predictions were displayed.
- Some images were classified incorrectly.
- Different images from the same category produced different results.

## 7. Final Testing Status

- Model Loading: Successful
- Dashboard Testing: Successful
- API GET Testing: Successful
- API POST Testing: Successful
- Six Category Testing: Completed
- Correct and Incorrect Predictions: Recorded

## 8. Conclusion

The AI-Based Smart Prediction System was successfully tested using the Streamlit dashboard and FastAPI. The system performed image classification for six categories. Both successful and unsuccessful predictions were recorded to evaluate the model's performance.