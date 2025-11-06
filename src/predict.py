
import numpy as np
from PIL import Image
import io
from utils.model_loader import load_model_cached
from utils.image_utils import preprocess_image

def predict_image_bytes(image_bytes, threshold=0.5):
    model = load_model_cached()
    img = preprocess_image(image_bytes)
    preds = model.predict(np.expand_dims(img, axis=0), verbose=0)[0][0]
    label = 'FAKE' if preds >= threshold else 'REAL'
    return {'prediction': label, 'confidence': float(preds) if preds>=0.5 else float(1-preds), 'raw_score': float(preds)}
