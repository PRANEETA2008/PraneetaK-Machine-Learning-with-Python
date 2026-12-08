"""
Machine Learning with Python - Iris Flower Classification
Student: Praneeta K

This is a beginner-friendly demonstration project.
It uses scikit-learn's built-in Iris dataset and a Decision Tree classifier.
Run: python iris_classifier.py
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load the sample dataset
iris = load_iris()
X = iris.data
y = iris.target

# 2. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3. Create and train the model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# 4. Make predictions
predictions = model.predict(X_test)

# 5. Evaluate the model
accuracy = accuracy_score(y_test, predictions)
print("MACHINE LEARNING WITH PYTHON")
print("Project: Iris Flower Classification")
print("-" * 40)
print(f"Number of samples: {len(X)}")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")
print(f"Model accuracy: {accuracy:.2%}")
print("\nClassification Report:")
print(classification_report(y_test, predictions, target_names=iris.target_names))
print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

# 6. Predict a new example (measurements are in centimetres)
sample = [[5.1, 3.5, 1.4, 0.2]]
predicted_class = model.predict(sample)[0]
print("\nExample flower measurements:", sample[0])
print("Predicted flower type:", iris.target_names[predicted_class])
