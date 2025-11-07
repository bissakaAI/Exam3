from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler

from fastapi import FastAPI
from pydantic import BaseModel
import joblib

from dotenv import load_dotenv
import os
import uvicorn
from typing import Optional

import numpy as np
import pandas as pd

# Loading th saved model
model= joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")



load_dotenv()
#Initializing the application
app = FastAPI()

#creating the pydantic model
class Winechemproperties(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar: float
    chlorides: float
    free_sulfur_dioxide: float   
    total_sulfur_dioxide: float  
    density: float
    pH: float
    sulphates: float
    alcohol: float


#Creating endpoints
@app.get("/")
def home():
    return{"message": "Welcome to White Wine Quality Predictor"}

#creating a prediciton endpoint

@app.post("/predict")
def predict(input: Winechemproperties):
    data_dict = input.dict()
    data_df = pd.DataFrame([data_dict])

    scaled_features = scaler.transform(data_df)
    prediction = model.predict(scaled_features)

    return {"predicted_quality": str(prediction[0])}


if __name__ == '__main__':
     uvicorn.run(app,host=os.getenv("host"),port=int(os.getenv("port")))










