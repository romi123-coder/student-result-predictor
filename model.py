import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

# Load dataset
df = pd.read_csv("student_data.csv")

# Show basic dataset information
print("First 5 rows of the dataset:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nMissing values in each column:")
print(df.isnull().sum())

print("\nUnique values in target column:")
print(df["result"].unique())

# Encode target column: Fail = 0, Pass = 1
df["result"] = df["result"].map({"Fail": 0, "Pass": 1})

print("\nEncoded target column:")
print(df["result"].head())

# Separate features and target
X = df[["study_hours", "sleep_hours", "attendance_percentage", "previous_scores", "exam_score"]]
y = df["result"]

print("\nFeatures (X) - first 5 rows:")
print(X.head())

print("\nTarget (y) - first 5 rows:")
print(y.head())

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining feature set shape:", X_train.shape)
print("Testing feature set shape:", X_test.shape)
print("Training target set shape:", y_train.shape)
print("Testing target set shape:", y_test.shape)

# Apply feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFirst 5 rows of scaled training features:")
print(X_train_scaled[:5])

print("\nFirst 5 rows of scaled testing features:")
print(X_test_scaled[:5])

# Train Logistic Regression model
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

print("\nModel training completed successfully.")

# Make predictions
y_pred = model.predict(X_test_scaled)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy Score:")
print(accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Fail", "Pass"]))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Plot confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Fail", "Pass"])
disp.plot()
plt.title("Confusion Matrix - Student Result Predictor")
plt.show()

# Create models folder if it does not exist
os.makedirs("models", exist_ok=True)

# Save scaler and model
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(model, "models/logistic_model.pkl")

print("\nScaler saved successfully at: models/scaler.pkl")
print("Model saved successfully at: models/logistic_model.pkl")