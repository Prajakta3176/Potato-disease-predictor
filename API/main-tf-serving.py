import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from fastapi import FastAPI, File , UploadFile
import uvicorn
from io import BytesIO
from PIL import Image
import requests

app = FastAPI()

endpoint = "http://localhost:8505/v1/models/potato_model:predict"


# MODEL = tf.keras.models.load_model("../Models/Model_1.keras")
# Save it in TensorFlow Serving format
# MODEL.export("D:/Coding_Folder/AI_ML/ML/projects/PotatoDiseasePrediction/Models/1")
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
    # predictions = MODEL.predict(image_batch)
    json_data = {
        "instances" : image_batch.tolist(),
        "signature_name" : "serving_default"
    }
    response = requests.post(endpoint, json=json_data)
    prediction = np.array(response.json()["predictions"][0])
    predicted_class = CLASS_NAMES[np.argmax(prediction)]
    confidence = np.max(prediction) * 100 
    return  {
        "Class" : predicted_class,
        "Confidence" : float(confidence)
    }


    




if __name__ == "__main__":
    uvicorn.run(app, host='localhost', port=8000) #command to run server