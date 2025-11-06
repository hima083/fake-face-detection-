
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from src.predict import predict_image_bytes
from utils.image_utils import read_imagefile
import uvicorn

app = FastAPI(title='Fake Face Detection', version='1.0')

@app.get('/health')
async def health():
    return {'status': 'ok'}

@app.post('/predict')
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail='File must be an image')
    img_bytes = await file.read()
    try:
        result = predict_image_bytes(img_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return JSONResponse(result)

if __name__ == '__main__':
    uvicorn.run('app.main:app', host='0.0.0.0', port=8000, reload=True)
