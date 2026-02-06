from pydantic import BaseModel, Field

class PredictRequest(BaseModel):
    experience: float = Field(..., ge=0, le=60, description="Years of experience")

class PredictResponse(BaseModel):
    prediction: float
