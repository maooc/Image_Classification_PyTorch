import os
import io
import torch
import numpy as np
import torch.nn as nn
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from torchvision.transforms import transforms
from ConvNet import ConvNet

app = FastAPI(
    title="Image Classification API",
    description="REST API for Intel Image Classification using PyTorch ConvNet",
    version="1.0.0"
)

CLASSES = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street"
]

MODEL_PATH = os.environ.get("MODEL_PATH", "image_classification_ConvNet/checkpoints/checkpoint_18_best.pth")
DEVICE = torch.device("cpu")

model = None
transformer = None
model_load_error = None


def load_model():
    global model, transformer, model_load_error
    
    transformer = transforms.Compose([
        transforms.Resize((150, 150)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
    model = ConvNet(num_classes=len(CLASSES)).to(DEVICE)
    
    if not os.path.exists(MODEL_PATH):
        model_load_error = f"Model file not found at {MODEL_PATH}"
        print(f"Warning: {model_load_error}")
        print("API will start but predictions will fail until model is available.")
        return
    
    try:
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()
        model_load_error = None
        print(f"Model loaded successfully from {MODEL_PATH}")
    except Exception as e:
        model_load_error = f"Failed to load model from {MODEL_PATH}: {str(e)}"
        print(f"Error: {model_load_error}")
        print("API will start but predictions will fail until model is properly loaded.")


@app.on_event("startup")
async def startup_event():
    load_model()


@app.get("/")
async def root():
    return {
        "message": "Image Classification API",
        "endpoints": {
            "/predict": "POST - Upload an image for classification",
            "/health": "GET - Check API health status",
            "/classes": "GET - Get list of available classes"
        }
    }


@app.get("/health")
async def health():
    model_loaded = model is not None and model_load_error is None
    return {
        "status": "healthy" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "model_path": MODEL_PATH,
        "device": str(DEVICE),
        "error": model_load_error
    }


@app.get("/classes")
async def get_classes():
    return {
        "classes": CLASSES,
        "num_classes": len(CLASSES)
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None or model_load_error is not None:
        raise HTTPException(
            status_code=503,
            detail=f"Model not available: {model_load_error or 'Model not initialized'}"
        )
    
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="File must be an image"
        )
    
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        image_tensor = transformer(image).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            predictions = model(image_tensor)
            softmax = nn.Softmax(dim=1)
            probabilities = softmax(predictions).squeeze().cpu().numpy()
        
        predicted_index = int(np.argmax(probabilities))
        predicted_class = CLASSES[predicted_index]
        confidence = float(probabilities[predicted_index])
        
        all_probabilities = {
            CLASSES[i]: float(probabilities[i]) 
            for i in range(len(CLASSES))
        }
        
        return JSONResponse(content={
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probabilities": all_probabilities,
            "filename": file.filename
        })
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing image: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
