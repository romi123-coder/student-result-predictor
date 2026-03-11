# Student Result Predictor

A machine learning web application that predicts whether a student will **Pass** or **Fail** based on academic and lifestyle features using **Logistic Regression**.

## Project Overview

This project was built as an end-to-end machine learning application using:

- **Python**
- **Pandas**
- **NumPy**
- **Scikit-learn**
- **Matplotlib**
- **Flask**
- **HTML**
- **CSS**

The model predicts student results using the following input features:

- Study Hours
- Sleep Hours
- Attendance Percentage
- Previous Scores
- Exam Score

---

## Features

- Data loading and preprocessing
- Target label encoding (`Pass` / `Fail`)
- Train-test split
- Feature scaling using `StandardScaler`
- Logistic Regression model training
- Model evaluation using:
  - Accuracy Score
  - Classification Report
  - Confusion Matrix
- Model and scaler saving using `joblib`
- Flask backend integration
- HTML/CSS frontend for real-time prediction
- Input validation and confidence score display

---

## Project Structure

```bash
student-result-predictor/
│
├── app.py
├── model.py
├── requirements.txt
├── README.md
├── .gitignore
├── student_data.csv
├── models/
│   ├── logistic_model.pkl
│   └── scaler.pkl
├── templates/
│   └── index.html
└── static/
    └── style.css

    ## Screenshots

### Home Page
![Home Page](screenshots/home-page.jpg)

### Prediction Result
![Prediction Result](screenshots/prediction-result.jpg)

### Model Evaluation
![Model Evaluation](screenshots/model-evaluation.jpg)