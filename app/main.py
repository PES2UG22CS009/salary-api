from fastapi import FastAPI, HTTPException
from app.schemas import PredictRequest, PredictResponse
from app.model_loader import get_model

app = FastAPI(title="Salary Prediction API", version="1.0.0")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        model = get_model()
        pred = model.predict([[req.experience]])[0]
        return PredictResponse(prediction=float(pred))
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")
