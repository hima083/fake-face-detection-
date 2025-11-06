
import io
import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    r = client.get('/health')
    assert r.status_code == 200 and r.json()['status'] == 'ok'

def test_predict_non_image():
    r = client.post('/predict', files={'file': ('test.txt', b'notanimage', 'text/plain')})
    assert r.status_code == 400

def test_predict_dummy_image(monkeypatch):
    from PIL import Image
    import numpy as np
    img = Image.new('RGB', (224,224), color=(73,109,137))
    buf = io.BytesIO()
    img.save(buf, format='JPEG')
    buf.seek(0)
    class DummyModel:
        def predict(self, x, verbose=0):
            import numpy as np
            return np.array([[0.8]])
    import utils.model_loader as ml
    ml.load_model_cached = lambda path='model/fake_face_model.h5': DummyModel()
    r = client.post('/predict', files={'file': ('img.jpg', buf, 'image/jpeg')})
    assert r.status_code == 200
    data = r.json()
    assert 'prediction' in data and data['prediction'] in ('FAKE', 'REAL')
