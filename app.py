import pandas as pd
import joblib
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import numpy as np

# --- 1. Define the input data model ---
# This matches the 22 features from your notebook
class ModelInput(BaseModel):
    Y1_OutputCurrent: float
    X1_CommandPosition: float
    X1_ActualPosition: float
    clamp_pressure: float
    Y1_CommandPosition: float
    Y1_ActualPosition: float
    X1_OutputCurrent: float
    X1_DCBusVoltage: float
    X1_OutputVoltage: float
    Y1_CommandVelocity: float
    Y1_ActualVelocity: float
    S1_DCBusVoltage: float
    X1_OutputPower: float
    Y1_OutputVoltage: float
    S1_OutputCurrent: float
    Y1_DCBusVoltage: float
    feedrate: float
    Y1_OutputPower: float
    S1_CurrentFeedback: float
    S1_ActualVelocity: float
    X1_CurrentFeedback: float
    S1_CommandVelocity: float

# --- 2. Initialize the FastAPI app ---
app = FastAPI()

# --- 3. Load your model ---
# This loads the .pkl file when the API starts
try:
    model = joblib.load("final_model_for_api.pkl")
    print("Model loaded successfully.")
except Exception as e:
    print(f"FATAL: Error loading model: {e}")
    model = None

# --- 4. Define API Endpoints ---
@app.get("/")
def read_root():
    """A simple endpoint to check if the API is running."""
    return {"status": "Model API is running!"}


@app.post("/predict")
def predict(input_data: ModelInput):
    """
    This endpoint makes a prediction using your loaded model.
    """
    if model is None:
        return {"error": "Model not loaded. Check server logs."}

    # This is the exact feature order your model expects
    feature_order = [
        "Y1_OutputCurrent", "X1_CommandPosition", "X1_ActualPosition", 
        "clamp_pressure", "Y1_CommandPosition", "Y1_ActualPosition", 
        "X1_OutputCurrent", "X1_DCBusVoltage", "X1_OutputVoltage", 
        "Y1_CommandVelocity", "Y1_ActualVelocity", "S1_DCBusVoltage", 
        "X1_OutputPower", "Y1_OutputVoltage", "S1_OutputCurrent", 
        "Y1_DCBusVoltage", "feedrate", "Y1_OutputPower", 
        "S1_CurrentFeedback", "S1_ActualVelocity", "X1_CurrentFeedback", 
        "S1_CommandVelocity"
    ]
    
    try:
        # Convert the input data to a DataFrame
        data_dict = input_data.dict()
        input_df = pd.DataFrame([data_dict], columns=feature_order)
        
        # Use the model's .predict() method
        result_df = model.predict(input_df)
        
        # Get the prediction (from your notebook's logic)
        prediction = result_df["tool_condition_prediction"].iloc[0]
        
        # Return the final prediction
        return {"tool_condition_prediction": int(prediction)}
    
    except Exception as e:
        return {"error": f"Prediction failed: {str(e)}"}

# --- 5. (Optional) Run for local testing ---
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
