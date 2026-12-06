import io
import joblib
import pandas as pd
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

app=FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)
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


@app.post("/predictfile")
async def predict_file(f: UploadFile = File(...)):
    try:
        content = await f.read()
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {e}")

    required_columns = feature
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required columns: {missing_columns}",
        )

    try:
        df["prediction"] = model.predict(df[required_columns]) * 100000
        output = io.StringIO()
        df.to_csv(output, index=False)
        output.seek(0)
        return StreamingResponse(
            output,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=predictions.csv"},
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

