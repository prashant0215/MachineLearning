import os

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, \
    f1_score


class Evaluator:
    def __init__(self, model):
        self.model = model

    def evaluate(self, predictions, y_test, report_dir, run_name="default"):
        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, average="weighted"),
            "recall": recall_score(y_test, predictions, average="weighted"),
            "f1": f1_score(y_test, predictions, average="weighted")
        }

        if self.model in  ["RandomForest", "Decision_Tree", "GBDT"]:
            report_path = os.path.join(report_dir, f"{run_name}_classification_report.txt")
            with open(report_path, "w") as f:
                f.write(classification_report(y_test, predictions))
                f.write("\nConfusion Matrix:\n")
                cm = confusion_matrix(y_test, predictions)
                f.write(np.array2string(cm))
            return metrics,cm
        else:
            raise ValueError("Model is not defined for registry")
