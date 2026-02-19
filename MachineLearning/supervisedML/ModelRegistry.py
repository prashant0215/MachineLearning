import os.path

import joblib


class ModelRegistry:
    @staticmethod
    def save(model, name: str, MODEL_DIR):
        path = os.path.join(MODEL_DIR, f"{name}.joblib")
        joblib.dump(model, path)
        return path


    @staticmethod
    def load(name: str, MODEL_DIR):
        path = os.path.join(MODEL_DIR, f"{name}.joblib")
        return joblib.load(path)