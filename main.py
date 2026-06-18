import io
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, Field
from fastapi.responses import StreamingResponse


app = FastAPI()

model = joblib.load("house_model.joblib")
features = joblib.load("house_features.joblib")

#input 
class HouseFeatures(BaseModel):
    # means medium income should be must of type float and gt = 0 means greater than
    MedInc : float = Field(gt=0, description="Median Income of neighbourHood")
    HouseAge: float = Field(gt=0, description="Average Age of House")
    AveRooms: float = Field(gt=0, description="Average numbers of house in the Property")
    AveBedrms: float = Field(gt=0, description="Average number of Bed Room in the house")
    Population: float = Field(gt=0, description="Total population of the Area")
    AveOccup: float = Field(gt=0, description="Average no of Occupants")
    Latitude: float = Field(ge=32, le=42 , description="Latitude")
    Longitude: float = Field(ge=-125, le=-114, description="Longitude")

@app.get("/")
def Home():
    return{
        "message": "California House Prediction",
        "status": "running",
        "endPoint": "Send request to /predict"
    }

# for checking the error deviation
@app.get("/health")
def health():
    return {
        "status": "running",
        "model": "RandomForestRegressor",
        "features": features,
        "avg_error": "$32,784"
    }

print(features)
#prediction
@app.post("/predict")
def predict_house_price(house_details: HouseFeatures):

    input_data = pd.DataFrame([house_details.model_dump()])
    print(input_data.columns.tolist())

    prediction = model.predict(input_data)[0]

    price_usd = prediction * 100000

    return {
        "predicted_price": f"${price_usd:,.0f}",
        "predicted_price_short": f"${prediction * 100000:,.0f}",
        "confidence_range": f"${price_usd-32784:,.0f} to ${price_usd+32784:,.0f}"
    }

@app.post("/predict-file")
# ... means its required
async def predict_file(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a file",
        )

    contents = await file.read()

    df = pd.read_csv(io.BytesIO(contents))


    try:
        missing_columns =[
            col for col in features
            if col not in df.columns
        ]

        if missing_columns:
            raise HTTPException(
                status_code=400,
                detail=f"Missing Colums: {missing_columns}"
            )

        predictions = model.predict(df[features])

        df["Predicted_Price_USD"] = [
            f"${p * 100000:,.0f}"
            for p in predictions
            ]

        output = io.StringIO()
        df.to_csv(output, index=False)

        if len(df) == 0:
            raise HTTPException(
                status_code=400,
                detail="CSV contains no rows"
            )

        output.seek(0)

        return StreamingResponse(
            output,
            media_type="text/csv",
            headers={
                "Content-Disposition":
                "attachment; filename=prediction.csv"
            }
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail= f"Prediction Failed: {str(e)}"
        )    