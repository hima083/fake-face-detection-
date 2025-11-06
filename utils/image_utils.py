
from PIL import Image
import numpy as np
import io

def read_imagefile(file) -> bytes:
    return file.read()

def preprocess_image(image_bytes, target_size=(224,224)):
    # Accept bytes or path-like
    if isinstance(image_bytes, (bytes, bytearray)):
        img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    else:
        img = Image.open(image_bytes).convert('RGB')
    img = img.resize(target_size)
    arr = np.array(img) / 255.0
    return arr.astype('float32')
