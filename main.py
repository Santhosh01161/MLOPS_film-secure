"""
FILM-SECURE · FastAPI Backend
==============================
Run locally:
  pip install fastapi uvicorn python-multipart jinja2
  uvicorn main:app --reload --port 8000
"""

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from fastapi.requests import Request

app = FastAPI(title="FILM-SECURE API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="template")


# ── Serve frontend ────────────────────────────────────────────────────────────

@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


# ── Upload video ──────────────────────────────────────────────────────────────

@app.post("/api/upload")
async def upload_video(
    file: UploadFile = File(...),
    interp_factor: int = Form(2),
    quality: str = Form("high"),
):
    # TODO: save file, create job, start pipeline
    return JSONResponse({"job_id": "test-job-001"})


# ── Poll job status ───────────────────────────────────────────────────────────

@app.get("/api/job/{job_id}")
async def get_job_status(job_id: str):
    # TODO: look up job and return real status
    return JSONResponse({
        "job_id":   job_id,
        "status":   "queued",
        "progress": 0,
        "message":  "Job received.",
        "result":   None,
    })


# ── Download result ───────────────────────────────────────────────────────────

@app.get("/api/download/{job_id}")
async def download_result(job_id: str):
    # TODO: return the enhanced video file or S3 redirect
    return JSONResponse({"detail": "Not implemented yet"}, status_code=501)