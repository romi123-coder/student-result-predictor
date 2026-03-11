from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load saved scaler and model
scaler = joblib.load("models/scaler.pkl")
model = joblib.load("models/logistic_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Read form inputs
        study_hours = float(request.form["study_hours"])
        sleep_hours = float(request.form["sleep_hours"])
        attendance_percentage = float(request.form["attendance_percentage"])
        previous_scores = float(request.form["previous_scores"])
        exam_score = float(request.form["exam_score"])

        # Basic validation
        if study_hours < 0 or sleep_hours < 0:
            raise ValueError("Study hours and sleep hours cannot be negative.")
        if not 0 <= attendance_percentage <= 100:
            raise ValueError("Attendance percentage must be between 0 and 100.")
        if not 0 <= previous_scores <= 100:
            raise ValueError("Previous scores must be between 0 and 100.")
        if not 0 <= exam_score <= 100:
            raise ValueError("Exam score must be between 0 and 100.")

        # Prepare input in model feature order
        input_data = np.array([[
            study_hours,
            sleep_hours,
            attendance_percentage,
            previous_scores,
            exam_score
        ]])

        # Scale and predict
        input_data_scaled = scaler.transform(input_data)
        prediction = model.predict(input_data_scaled)[0]
        probability = model.predict_proba(input_data_scaled)[0]

        result = "Pass" if prediction == 1 else "Fail"
        confidence = round(max(probability) * 100, 2)

        return render_template(
            "index.html",
            prediction_text=f"Predicted Result: {result}",
            confidence_text=f"Confidence: {confidence}%",
            study_hours=study_hours,
            sleep_hours=sleep_hours,
            attendance_percentage=attendance_percentage,
            previous_scores=previous_scores,
            exam_score=exam_score
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}",
            confidence_text="",
            study_hours=request.form.get("study_hours", ""),
            sleep_hours=request.form.get("sleep_hours", ""),
            attendance_percentage=request.form.get("attendance_percentage", ""),
            previous_scores=request.form.get("previous_scores", ""),
            exam_score=request.form.get("exam_score", "")
        )


if __name__ == "__main__":
    app.run(debug=True)