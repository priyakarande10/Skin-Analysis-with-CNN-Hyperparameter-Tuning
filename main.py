
from fastapi import FastAPI, UploadFile, File
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.vgg16 import preprocess_input

app = FastAPI(title="Skin Disease Detection API")

# Load models once at startup
vgg_model = tf.keras.applications.VGG16(weights="imagenet", include_top=False, input_shape=(180,180,3))
skin_model = tf.keras.models.load_model("skin_model1.keras")

CLASS_NAMES = ["Acne", "Eczema", "Psoriasis", "Hyperpigmentation", "Normal"]

CLASS_RESPONSES = {
    "Acne": {
        "description": "Acne is a common skin condition caused by clogged hair follicles.",
        "possible_causes": ["Excess oil", "Hormonal changes", "Bacteria"],
        "care_tips": ["Clean gently", "Avoid touching face"],
        "medical_note": "Consult a dermatologist for severe acne."
    }
}

def predict_skin_disease(image_bytes):
    npimg = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (180, 180))

    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)

    features = vgg_model.predict(img)
    features = features.reshape(1, -1)

    preds = skin_model.predict(features)[0]
    idx = np.argmax(preds)

    return CLASS_NAMES[idx], float(preds[idx])

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    predicted_class, confidence = predict_skin_disease(image_bytes)

    info = CLASS_RESPONSES.get(predicted_class, {})

    return {
        "predicted_disease": predicted_class,
        "confidence": round(confidence * 100, 2),
        "description": info.get("description", "No description available"),
        "possible_causes": info.get("possible_causes", []),
        "care_tips": info.get("care_tips", []),
        "medical_note": info.get("medical_note", "Not a medical diagnosis")
    }
from fastapi import FastAPI, UploadFile, File
from services.recommendation_service import get_acne_recommendation

app = FastAPI(title="Skin Analysis API")

@app.post("/analyze-skin")
async def analyze_skin(file: UploadFile = File(...)):
    
    # 1️⃣ Your existing ML prediction logic
    prediction = {
        "condition": "acne",
        "acne_type": "comedonal",
        "confidence": 0.87
    }

    response = {
        "prediction": prediction
    }

    # 2️⃣ Add OTC logic ONLY if acne
    if prediction["condition"] == "acne":
        response["otc_recommendation"] = get_acne_recommendation(
            prediction.get("acne_type", "general")
        )

        response["disclaimer"] = (
            "OTC suggestions are informational only. "
            "Consult a dermatologist for severe or persistent acne."
        )

    return response
