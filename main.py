from fastapi import FastAPI, HTTPException, Depends, UploadFile
from src.utils.config import APP_NAME, VERSION
from src.utils.schemas import PredictionResponse
from src.inference import Predict

#Initialize an app
app = FastAPI(title=APP_NAME, version=VERSION)


@app.get('/', tags=['check'])
async def home():
    return {
        "app_name": APP_NAME,
        "version": VERSION,
        "status": "up & running"
    }



@app.post("/classify", tags=['CNN'], response_model=PredictionResponse)
async def classify(file: UploadFile):
    try:
        if not file.content_type.startswith('image/'):
            raise HTTPException(400, "File must be an image")
            
        contents = await file.read()
        response = Predict(contents)
        return PredictionResponse(**response)
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error making predictions: {str(e)}")
