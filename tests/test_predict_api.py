import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

EXPECTED = {
    0: 25792.20019866869,
    1: 35242.16252012376,
    2: 44692.12484157884,
    3: 54142.087163033924,
    4: 63592.049484489,
    5: 73042.01180594409,
    6: 82491.97412739915,
    7: 91941.93644885422,
    8: 101391.89877030932,
    9: 110841.86109176438,
    10: 120291.82341321948,
}

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

@pytest.mark.parametrize("experience, expected", sorted(EXPECTED.items()))
def test_predict_0_to_10(experience, expected):
    r = client.post("/predict", json={"experience": experience})
    assert r.status_code == 200, r.text

    data = r.json()
    assert "prediction" in data

    pred = data["prediction"]
    assert np.isclose(pred, expected, atol=1e-6), f"exp={experience}, got={pred}, expected={expected}"

def test_invalid_experience_negative():
    r = client.post("/predict", json={"experience": -1})
    # Pydantic validation typically returns 422
    assert r.status_code in (400, 422)

def test_invalid_payload():
    r = client.post("/predict", json={"exp": 5})
    assert r.status_code in (400, 422)
