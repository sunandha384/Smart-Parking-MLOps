
from fastapi import FastAPI
from pydantic import BaseModel, Field, model_validator
import pandas as pd
import joblib

app = FastAPI(title="Smart Parking Risk Prediction")
model = joblib.load("model.pkl")

features = [
    "current_occupancy", "capacity", "expected_arrivals",
    "departures", "visitor_count", "campus_activity",
    "hour", "occupancy_rate", "projected_occupancy"
]

class ParkingInput(BaseModel):
    current_occupancy: int = Field(ge=0)
    capacity: int = Field(gt=0)
    expected_arrivals: int = Field(ge=0)
    departures: int = Field(ge=0)
    visitor_count: int = Field(ge=0)
    campus_activity: int = Field(ge=1, le=5)
    hour: int = Field(ge=0, le=23)

    @model_validator(mode="after")
    def check_occupancy(self):
        if self.current_occupancy > self.capacity:
            raise ValueError("Occupancy exceeds capacity")
        return self

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: ParkingInput):
    row = pd.DataFrame([data.model_dump()])
    row["occupancy_rate"] = (
        row["current_occupancy"] / row["capacity"]
    )
    row["projected_occupancy"] = (
        row["current_occupancy"]
        + row["expected_arrivals"]
        - row["departures"]
    )

    result = model.predict(row[features])[0]
    return {"prediction": result, "risk_class": result}
