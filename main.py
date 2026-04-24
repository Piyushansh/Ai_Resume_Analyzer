from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
from utils.parser import extract_text_from_pdf
from utils.llm_engine import analyze_resume_with_llm

app = FastAPI(title="AI Resume Analyzer API")

# Allow your React frontend to communicate with this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/analyze-resume/")
async def analyze_resume(file: UploadFile = File(...)):
    # 1. Validate the file type
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # 2. Save the file temporarily
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # 3. Extract text from the PDF
    resume_text = extract_text_from_pdf(file_path)
    
    # 4. Delete the temporary file to save server space
    os.remove(file_path)
    
    if not resume_text or "Error" in resume_text:
        raise HTTPException(status_code=500, detail="Could not extract text from the PDF. Ensure it is not image-based or corrupted.")

    # 5. Send the text to the LLM
    llm_analysis = analyze_resume_with_llm(resume_text)

    # 6. Handle AI errors
    if "error" in llm_analysis:
        raise HTTPException(status_code=500, detail=llm_analysis["error"])

    # 7. Return the structured data to the frontend
    return {
        "filename": file.filename,
        "analysis_results": llm_analysis
    }