import os
from typing import List, Dict, Any

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from ultralytics import YOLO
from io import BytesIO
from PIL import Image
import numpy as np

app = FastAPI(title="YOLO11 Inference Service")
model: YOLO | None = None


@app.on_event("startup")
async def startup_event():
    global model
    model_path = os.getenv("MODEL_PATH", "yolo11n.pt")
    # Loading the model will cause ultralytics to download weights if not present
    try:
        model = YOLO(model_path)
    except Exception as e:
        # expose the error for easier debugging in container logs
        raise RuntimeError(f"Failed to load model '{model_path}': {e}")


@app.get("/")
async def root():
    return {"service": "yolov11-fastapi", "model_loaded": model is not None}


def _parse_results(r) -> List[Dict[str, Any]]:
    """Convert ultralytics result to JSON-friendly list of detections."""
    detections: List[Dict[str, Any]] = []
    if r is None:
        return detections

    boxes = getattr(r, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return detections

    # boxes.xyxy, boxes.conf, boxes.cls
    try:
        xyxy = boxes.xyxy.tolist()  # list of [x1,y1,x2,y2]
        confs = boxes.conf.tolist()
        cls_ids = boxes.cls.tolist()
    except Exception:
        # fallback if attributes missing
        return detections

    names = getattr(model, "names", {}) if model is not None else {}

    for i, box in enumerate(xyxy):
        x1, y1, x2, y2 = box
        cid = int(cls_ids[i])
        detections.append({
            "xmin": float(x1),
            "ymin": float(y1),
            "xmax": float(x2),
            "ymax": float(y2),
            "confidence": float(confs[i]),
            "class_id": cid,
            "class_name": names.get(cid, str(cid)),
        })

    return detections


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    contents = await file.read()
    try:
        img = Image.open(BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    # Convert to numpy array
    arr = np.asarray(img)

    # Run inference; use predict() for more control
    try:
        results = model.predict(source=arr, imgsz=640)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

    if not results or len(results) == 0:
        return JSONResponse({"detections": []})

    detections = _parse_results(results[0])

    return JSONResponse({"detections": detections})
