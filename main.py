import joblib
import pandas as pd
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field

app=FastAPI()
model=joblib.load("house.joblib")
feature=joblib.load("housefeature.joblib")
print(feature)
class input(BaseModel):
    MedInc:float
    HouseAge:float
    AveRooms:float
    AveBedrms:float
    Population:float
    AveOccup:float
    Latitude:float
    Longitude:float
@app.get("/")
def home():
    return {"california house prediction"}
@app.get("/health")
def health():
    return { "model":"randomforestregression","features":feature,"avgerror":32773}
@app.post("/predict")
def predict(f:input):
    try:
        input_data=pd.DataFrame([{
            "MedInc":f.MedInc,
            "HouseAge":f.HouseAge,
            "AveRooms":f.AveRooms,
            "AveBedrms":f.AveBedrms,
            "Population":f.Population,
            "AveOccup":f.AveOccup,
            "Latitude":f.Latitude,
            "Longitude":f.Longitude
        }])
        return {model.predict(input_data)[0]*100000}
    except Exception as e:
        raise HTTPException(status_code=404,detail=e)

