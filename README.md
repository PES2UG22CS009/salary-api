# Salary Prediction API

## Overview

This project provides a simple **FastAPI-based REST API** to predict salary based on years of experience using a trained machine learning model (`salary_model.pkl`).

---

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## Run API

```bash
uvicorn app.main:app --reload
```

Open:

* Swagger UI: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
* Health Check: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

---

## Predict Salary

**POST** `/predict`

Request:

```json
{
  "experience": 5
}
```

Response:

```json
{
  "prediction": 73042.01
}
```

---

## Run Tests

```bash
pytest -q
```
