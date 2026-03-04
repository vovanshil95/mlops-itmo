import os
import warnings
os.environ["GIT_PYTHON_REFRESH"] = "quiet"
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from evidently import Dataset, DataDefinition
from evidently.presets import DataDriftPreset
from evidently import Report

iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)

# Reference - первые 100 строк
reference = df.iloc[:100]

# Current - последние 50 строк с шумом (имитация drift)
current = df.iloc[100:].copy()
current += np.random.normal(0, 0.5, current.shape)

report = Report([DataDriftPreset()])
my_eval = report.run(reference_data=reference, current_data=current)
my_eval.save_html("/home/vladimir/lab3/evidently_report.html")

print("Report saved to ~/lab3/evidently_report.html")
