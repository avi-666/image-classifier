Bug Report

Project Name

AI-Based Smart Prediction System – Image Classification

Issue 1: Trained Model File Missing

- Location: "models/best_model.keras"
- Previous Observation: The trained model file was unavailable.
- Resolution: The trained model file is now available and loaded successfully.
- Testing Result: "model_loaded: true"
- Status: Resolved

Issue 2: Dashboard Code Missing

- Location: "dashboard/app.py"
- Previous Observation: The dashboard file was empty during earlier testing.
- Resolution: Dashboard is now running successfully.
- Testing Result: Plastic bottle image uploaded and prediction results displayed, including Top 3 predictions.
- Status: Resolved

Final Testing

- GET API: Successful (200 OK)
- POST API: Successful (200 OK)
- Actual Model Prediction: Successful
- Predicted Class: Plastic
- Confidence: 97.09%
- Dummy Mode: False
- Dashboard Testing: Successful

Conclusion

The previously reported issues have been resolved. The trained model is loaded successfully, the dashboard is working, and both API endpoints have been tested successfully using an actual model prediction.