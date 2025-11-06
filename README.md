
# Fake Face Detection System — Advanced (Recruiter-ready)

This repository contains an advanced, production-oriented fake-face detection system using **transfer learning** (MobileNetV2), served via **FastAPI**, with model caching, Dockerfile, and CI workflow for tests and linting.

**Features**
- Transfer-learning based CNN (MobileNetV2) for robust feature extraction
- Training pipeline with data augmentation, class weighting, and callbacks
- FastAPI service with `/predict` endpoint for image uploads (returns prediction + confidence)
- Model loader with caching to speed up inference
- Unit tests with `pytest` (FastAPI TestClient)
- Dockerfile for containerizing the app
- GitHub Actions CI workflow (lint + tests)

> Note: The repo does not include large datasets or pretrained model binaries. Use your own datasets placed under `data/real/` and `data/fake/` and run `python src/train_model.py` to produce `model/fake_face_model.h5`.

## Quick start (local)
```bash
pip install -r requirements.txt
# Prepare dataset folders: data/real/ and data/fake/ (images)
python src/train_model.py --epochs 10 --batch-size 16
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
curl -F "file=@sample.jpg" http://127.0.0.1:8000/predict
```

## Files of interest
- `src/train_model.py` — full training pipeline
- `src/predict.py` — helper for inference
- `app/main.py` — FastAPI app
- `utils/image_utils.py` — image read & preprocess
- `utils/model_loader.py` — model caching
- `Dockerfile` — containerization
- `.github/workflows/ci.yml` — CI (lint, pytest)
