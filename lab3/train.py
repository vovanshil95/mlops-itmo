import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

import os
import warnings

os.environ["MLFLOW_TRACKING_INSECURE_TLS"] = "true"
warnings.filterwarnings("ignore")
os.environ["GIT_PYTHON_REFRESH"] = "quiet"

import os
import warnings
import logging

os.environ["MLFLOW_TRACKING_INSECURE_TLS"] = "true"
warnings.filterwarnings("ignore")


mlflow.set_tracking_uri("https://mlflow.labs.itmo.loc")
mlflow.set_experiment("iris-classification")

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Входной пример для сигнатуры модели
input_example = X_train[:5]

# Запуск 1 - RandomForest
with mlflow.start_run(run_name="random-forest"):
    n_estimators = 100
    max_depth = 5
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mlflow.log_param("model_type", "RandomForest")
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_metric("accuracy", accuracy_score(y_test, preds))
    mlflow.log_metric("f1_score", f1_score(y_test, preds, average="weighted"))
    mlflow.sklearn.log_model(
        model,
        name="model",
        input_example=input_example,
        registered_model_name="IrisClassifier"
    )
    print(f"RandomForest accuracy: {accuracy_score(y_test, preds):.4f}")

# Запуск 2 - LogisticRegression
with mlflow.start_run(run_name="logistic-regression"):
    C = 1.0
    model2 = LogisticRegression(C=C, max_iter=200, random_state=42)
    model2.fit(X_train, y_train)
    preds2 = model2.predict(X_test)

    mlflow.log_param("model_type", "LogisticRegression")
    mlflow.log_param("C", C)
    mlflow.log_metric("accuracy", accuracy_score(y_test, preds2))
    mlflow.log_metric("f1_score", f1_score(y_test, preds2, average="weighted"))
    mlflow.sklearn.log_model(
        model2,
        name="model",
        input_example=input_example,
        registered_model_name="IrisClassifier"
    )
    print(f"LogisticRegression accuracy: {accuracy_score(y_test, preds2):.4f}")

print("Done! Check MLflow UI at https://mlflow.labs.itmo.loc")

