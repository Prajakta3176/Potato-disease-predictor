import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from fastapi import FastAPI, File , UploadFile
import uvicorn
from io import BytesIO
from PIL import Image

app = FastAPI()

# endpoint = "http://localhost:8501/v1/models/potato_model/versions/1:predict"
# for latest version of the model
# endpoint = "http://localhost:8501/v1/models/potato_model:predict"


MODEL = tf.keras.models.load_model("../Models/Model_1.keras")
CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]

@app.get("/ping")
async def ping():
    return {"message" : "Hello, I'm Potato Disease Prediction API"}

def read_file_as_image(data) -> np.ndarray:
    image = Image.open(BytesIO(data))
    return np.array(image)


@app.post("/predict")
async def predict (
    file : UploadFile = File(...)
):
    bytes = await file.read()
    image = read_file_as_image(bytes)
    image_batch = np.expand_dims(image,0)
    predictions = MODEL.predict(image_batch)
    predicted_class = CLASS_NAMES[np.argmax(predictions[0])]
    confidence = np.max(predictions[0]) * 100 
    return  {
        "Class" : predicted_class,
        "Confidence" : float(confidence)
    }


    




if __name__ == "__main__":
    uvicorn.run(app, host='localhost', port=8000) #command to run server