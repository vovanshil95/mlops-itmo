import os
import warnings
import logging

os.environ["GIT_PYTHON_REFRESH"] = "quiet"
warnings.filterwarnings("ignore")
logging.getLogger("mlflow").setLevel(logging.ERROR)

import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Загружаем последнюю версию модели из Registry
model = mlflow.sklearn.load_model("models:/IrisClassifier/latest")

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Тест 1 - точность на тестовой выборке
preds = model.predict(X_test)
print(f"Test 1 - Accuracy: {accuracy_score(y_test, preds):.4f}")

# Тест 2 - предсказание одного примера
sample = X_test[:1]
print(f"Test 2 - Single prediction: {model.predict(sample)[0]} (expected: {y_test[0]})")

# Тест 3 - classification report
print("Test 3 - Classification Report:")
print(classification_report(y_test, preds, target_names=load_iris().target_names))
