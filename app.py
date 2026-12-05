from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def home():
    return {
        "message": "Telco Churn Prediction API Running"
    }

@app.get("/health")
def health():
    return {
        "status": "healthy"
    }