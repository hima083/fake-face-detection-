
from functools import lru_cache
import tensorflow as tf

@lru_cache(maxsize=1)
def load_model_cached(path='model/fake_face_model.h5'):
    # Load model once and cache it during the process lifetime
    model = tf.keras.models.load_model(path)
    return model
