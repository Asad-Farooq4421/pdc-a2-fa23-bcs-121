import io
import json
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms, models
from fastapi import FastAPI, File, UploadFile, HTTPException

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model.pt"
METRICS_PATH = APP_DIR / "metrics.json"

app = FastAPI(title="Food-101 Classifier API", version="1.0.0")

device = torch.device("cpu")
model = None
classes = []

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_artifacts():
    global model, classes
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model weights not found at {MODEL_PATH}")
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    classes = checkpoint["classes"]
    net = models.resnet50(weights=None)
    net.fc = nn.Linear(net.fc.in_features, len(classes))
    net.load_state_dict(checkpoint["model_state_dict"])
    net.eval()
    model = net


@app.on_event("startup")
def startup_event():
    load_artifacts()


@app.get("/accuracy")
def get_accuracy():
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=500, detail="metrics.json not found")
    data = json.loads(METRICS_PATH.read_text())
    return {
        "accuracy": float(data["accuracy"]),
        "model_version": str(data["model_version"]),
        "trained_on_batch": str(data["trained_on_batch"]),
        "gpus": int(data["gpus"]),
        "train_minutes": float(data["train_minutes"]),
        "student_id": str(data["student_id"]),
    }


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        raw_bytes = await image.read()
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

    tensor = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        conf, idx = torch.max(probs, dim=0)

    return {
        "label": classes[int(idx)],
        "confidence": round(float(conf), 4),
    }