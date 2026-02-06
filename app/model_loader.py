import os
import joblib

MODEL_PATH = os.getenv("MODEL_PATH", "salary_model.pkl")

_model = None

def get_model():
    """
    Lazy-load the model only once (on first request).
    This keeps startup fast and avoids re-loading on every call.
    """
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")
        _model = joblib.load(MODEL_PATH)
    return _model
