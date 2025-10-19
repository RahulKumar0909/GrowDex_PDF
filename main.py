from fastapi import FastAPI, UploadFile, File
from .pipeline import run_pipeline
import tempfile
import os

app = FastAPI()

@app.get("/")
def home():
    return {"message": "PDF/PPT Analysis API running"}

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=file.filename) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        # Run the full pipeline
        result = run_pipeline(tmp_path)
        return {"status": "success", "data": result}
    finally:
        # Clean up temporary file
        os.unlink(tmp_path)
