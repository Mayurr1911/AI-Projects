import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load dataset (assuming a CSV file with features and target)
# For demonstration, using a simple dataset like diabetes from sklearn
from sklearn.datasets import load_diabetes
data = load_diabetes()
X = data.data
y = (data.target > data.target.mean()).astype(int)  # Binary classification for disease prediction

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Model Accuracy: {accuracy:.2f}")

# Save model
joblib.dump(model, 'disease_prediction_model.pkl')
