YOLO11 FastAPI service

This microservice hosts Ultralytics YOLO11 (yolo11n by default) behind a small FastAPI app.

Quick start (Docker):

1. Build and run with docker-compose from repository root:

   docker-compose up --build -d

2. The service will be available at http://localhost:8000

Endpoints:
- GET / - simple status
- POST /predict - upload an image file as `file` form field. Returns JSON detections.

Notes:
- The container installs `ultralytics` which will automatically download the `yolo11n.pt` weights when first used. You can set the environment variable `MODEL_PATH` to point to a local `.pt` file or a different model name/path.
- For production, export to ONNX/TensorRT and use appropriate runtime.
