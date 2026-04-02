# FILM-Secure: Frontend ↔ MLOps Pipeline Integration Guide

## Overview

This guide walks you through wiring the frontend website to your FastAPI backend and AWS MLOps pipeline as described in your proposal. The flow is:

```
Browser  →  FastAPI (backend)  →  S3 (storage)  →  Job Queue  →  EC2 GPU Worker  →  S3 (output)
         ←  polling /api/job/{id}  ←  Worker updates job status
         ←  /api/download/{id}  ←  pre-signed S3 URL
```

---

## Step 1 — Project Structure

Set up your project like this:

```
film-secure/
├── frontend/
│   └── film-secure-frontend.html      ← the HTML file you received
├── backend/
│   ├── main.py                        ← FastAPI app
│   ├── worker.py                      ← GPU inference worker
│   ├── config.py                      ← environment / AWS config
│   └── requirements.txt
├── ml/
│   └── film_inference.py              ← FILM model wrapper
└── docker/
    ├── Dockerfile.api
    └── Dockerfile.worker
```

---

## Step 2 — Install Backend Dependencies

```bash
pip install fastapi uvicorn python-multipart boto3 redis celery torch
```

`requirements.txt`:
```
fastapi==0.111.0
uvicorn==0.29.0
python-multipart==0.0.9
boto3==1.34.0
redis==5.0.4
celery==5.3.6
torch>=2.0.0
torchvision>=0.15.0
```

---

## Step 3 — FastAPI Backend (`backend/main.py`)

This is the core backend that the frontend talks to. It handles three endpoints:

- `POST /api/upload` — receives the video file, uploads to S3, creates a job
- `GET  /api/job/{job_id}` — returns job status (frontend polls this)
- `GET  /api/download/{job_id}` — returns a pre-signed S3 download URL

```python
# backend/main.py

import uuid, boto3, redis, json
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

app = FastAPI(title="FILM-Secure API")

# Allow requests from your frontend origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # ← tighten this in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# AWS / Redis config — set these as environment variables in production
S3_BUCKET      = "film-secure-videos"
AWS_REGION     = "ap-southeast-1"
REDIS_URL      = "redis://localhost:6379/0"

s3     = boto3.client("s3", region_name=AWS_REGION)
r      = redis.from_url(REDIS_URL)


# ─── ENDPOINT 1: Upload ───────────────────────────────────────────
@app.post("/api/upload")
async def upload_video(
    file:             UploadFile = File(...),
    interp_factor:    str        = Form("4"),
    quality:          str        = Form("high"),
    recursion_depth:  str        = Form("3"),
):
    job_id = str(uuid.uuid4())
    s3_key = f"uploads/{job_id}/{file.filename}"

    # 1. Upload raw video to S3
    contents = await file.read()
    s3.put_object(
        Bucket=S3_BUCKET,
        Key=s3_key,
        Body=contents,
        ContentType=file.content_type or "video/mp4",
    )

    # 2. Store job metadata in Redis
    job_meta = {
        "job_id":         job_id,
        "status":         "queued",
        "progress":       0,
        "message":        "Job created, waiting for worker",
        "s3_input_key":   s3_key,
        "interp_factor":  interp_factor,
        "quality":        quality,
        "recursion_depth": recursion_depth,
        "filename":       file.filename,
        "result":         None,
    }
    r.set(f"job:{job_id}", json.dumps(job_meta), ex=86400)   # expires in 24h

    # 3. Push job_id onto the Celery / Redis queue for the worker to pick up
    r.rpush("film_job_queue", job_id)

    return {"job_id": job_id}


# ─── ENDPOINT 2: Poll Status ──────────────────────────────────────
@app.get("/api/job/{job_id}")
def get_job_status(job_id: str):
    raw = r.get(f"job:{job_id}")
    if not raw:
        raise HTTPException(status_code=404, detail="Job not found")
    return json.loads(raw)


# ─── ENDPOINT 3: Download ─────────────────────────────────────────
@app.get("/api/download/{job_id}")
def download_video(job_id: str):
    raw = r.get(f"job:{job_id}")
    if not raw:
        raise HTTPException(status_code=404, detail="Job not found")

    job = json.loads(raw)
    if job["status"] != "done":
        raise HTTPException(status_code=400, detail="Job not complete yet")

    output_key = job["result"]["s3_output_key"]

    # Generate a 1-hour pre-signed URL — no credentials exposed to client
    url = s3.generate_presigned_url(
        "get_object",
        Params={"Bucket": S3_BUCKET, "Key": output_key},
        ExpiresIn=3600,
    )
    return {"download_url": url}
```

**Run the API server:**
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## Step 4 — GPU Worker (`backend/worker.py`)

This runs on your EC2 GPU instance. It picks jobs off the queue, calls the FILM model, and updates job status in Redis.

```python
# backend/worker.py

import json, time, boto3, redis
from ml.film_inference import run_film_inference   # your FILM wrapper

S3_BUCKET = "film-secure-videos"
REDIS_URL  = "redis://localhost:6379/0"

s3 = boto3.client("s3", region_name="ap-southeast-1")
r  = redis.from_url(REDIS_URL)


def update_job(job_id, **kwargs):
    """Helper: update job fields in Redis."""
    raw = r.get(f"job:{job_id}")
    job = json.loads(raw)
    job.update(kwargs)
    r.set(f"job:{job_id}", json.dumps(job), ex=86400)


def process_job(job_id):
    raw = r.get(f"job:{job_id}")
    job = json.loads(raw)

    try:
        # ── Stage: preprocessing ──────────────────────────────────
        update_job(job_id, status="preprocessing", progress=35,
                   message="Extracting frames from source video...")

        # Download source video from S3
        local_input = f"/tmp/{job_id}_input.mp4"
        s3.download_file(S3_BUCKET, job["s3_input_key"], local_input)

        # ── Stage: inference ──────────────────────────────────────
        update_job(job_id, status="inference", progress=60,
                   message="Running FILM interpolation on GPU...")

        local_output = f"/tmp/{job_id}_output.mp4"
        metadata = run_film_inference(
            input_path      = local_input,
            output_path     = local_output,
            interp_factor   = int(job["interp_factor"]),
            recursion_depth = int(job["recursion_depth"]),
            quality         = job["quality"],
        )

        # ── Stage: export ─────────────────────────────────────────
        update_job(job_id, status="exporting", progress=88,
                   message="Uploading enhanced video to S3...")

        output_key = f"outputs/{job_id}/enhanced_{job['filename']}"
        s3.upload_file(local_output, S3_BUCKET, output_key,
                       ExtraArgs={"ContentType": "video/mp4"})

        # ── Done ──────────────────────────────────────────────────
        update_job(
            job_id,
            status   = "done",
            progress = 100,
            message  = "Processing complete",
            result   = {
                "s3_output_key": output_key,
                "original_fps":  metadata["original_fps"],
                "enhanced_fps":  metadata["enhanced_fps"],
                "frames_added":  metadata["frames_added"],
                "psnr":          metadata["psnr"],
            },
        )

    except Exception as e:
        update_job(job_id, status="failed", message=str(e))
        raise


def main():
    print("[worker] Listening for jobs...")
    while True:
        # Blocking pop — waits up to 5 seconds then loops
        item = r.blpop("film_job_queue", timeout=5)
        if item:
            _, job_id_bytes = item
            job_id = job_id_bytes.decode()
            print(f"[worker] Processing job {job_id}")
            try:
                process_job(job_id)
            except Exception as e:
                print(f"[worker] Job {job_id} failed: {e}")


if __name__ == "__main__":
    main()
```

**Run the worker on your EC2 GPU instance:**
```bash
python -m backend.worker
```

---

## Step 5 — FILM Model Wrapper (`ml/film_inference.py`)

Wrap the FILM model so the worker can call it cleanly:

```python
# ml/film_inference.py

import cv2, torch, numpy as np
from pathlib import Path

# Load the FILM model (replace with your actual checkpoint path)
MODEL_CHECKPOINT = "/opt/ml/model/film_net.pt"

def run_film_inference(
    input_path: str,
    output_path: str,
    interp_factor: int = 4,
    recursion_depth: int = 3,
    quality: str = "high",
) -> dict:
    """
    Run FILM interpolation on a video.
    Returns metadata dict with fps info and quality metrics.
    """
    model = load_film_model(MODEL_CHECKPOINT)
    model.eval()

    cap    = cv2.VideoCapture(input_path)
    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    width    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    enhanced_fps = orig_fps * interp_factor
    fourcc       = cv2.VideoWriter_fourcc(*'mp4v')
    out          = cv2.VideoWriter(output_path, fourcc, enhanced_fps, (width, height))

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    frames_added = 0
    psnr_scores  = []

    with torch.no_grad():
        for i in range(len(frames) - 1):
            frame_a = frames[i]
            frame_b = frames[i + 1]

            out.write(frame_a)

            # Generate interp_factor - 1 intermediate frames
            for j in range(1, interp_factor):
                t = j / interp_factor
                interp = interpolate_frames(model, frame_a, frame_b, t)
                out.write(interp)
                frames_added += 1

                # Compute PSNR (only on a subset for speed)
                if i % 10 == 0 and j == interp_factor // 2:
                    psnr_scores.append(compute_psnr(interp, frame_b))

        out.write(frames[-1])   # write last frame

    out.release()

    avg_psnr = round(float(np.mean(psnr_scores)), 2) if psnr_scores else 0.0

    return {
        "original_fps":  round(orig_fps, 2),
        "enhanced_fps":  round(enhanced_fps, 2),
        "frames_added":  frames_added,
        "psnr":          avg_psnr,
    }


def load_film_model(checkpoint_path):
    """Load the FILM PyTorch model from checkpoint."""
    # Replace with your actual FILM model class import
    # from film_net.model import FilmNet
    # model = FilmNet()
    # model.load_state_dict(torch.load(checkpoint_path, map_location='cuda'))
    # return model.cuda()
    raise NotImplementedError("Replace with your actual FILM model loading code")


def interpolate_frames(model, frame_a, frame_b, t: float):
    """Call FILM model to produce an intermediate frame at time t."""
    # Convert frames to tensors, run model, convert back
    # This is model-specific — refer to FILM paper's inference code
    raise NotImplementedError("Replace with your FILM model's inference call")


def compute_psnr(pred, target):
    mse = np.mean((pred.astype(float) - target.astype(float)) ** 2)
    if mse == 0:
        return 100.0
    return 20 * np.log10(255.0 / np.sqrt(mse))
```

---

## Step 6 — Configure the Frontend

Open `film-secure-frontend.html` and update the configuration block at the top of the `<script>` tag:

```js
// Change this to your deployed FastAPI server address
const API_BASE_URL = 'https://your-api-server.com';   // ← update this

// Polling interval in milliseconds (3000 = poll every 3 seconds)
const POLL_INTERVAL_MS = 3000;
```

If you are running locally for development:
```js
const API_BASE_URL = 'http://localhost:8000';
```

---

## Step 7 — AWS S3 Bucket Setup

Run this once to create and configure your S3 bucket:

```bash
# Create bucket (update region as needed)
aws s3api create-bucket \
  --bucket film-secure-videos \
  --region ap-southeast-1 \
  --create-bucket-configuration LocationConstraint=ap-southeast-1

# Block all public access (downloads use pre-signed URLs)
aws s3api put-public-access-block \
  --bucket film-secure-videos \
  --public-access-block-configuration \
    "BlockPublicAcls=true,IgnorePublicAcls=true,\
     BlockPublicPolicy=true,RestrictPublicBuckets=true"

# Set lifecycle policy to auto-delete uploads after 7 days
aws s3api put-bucket-lifecycle-configuration \
  --bucket film-secure-videos \
  --lifecycle-configuration '{
    "Rules": [{
      "ID": "auto-cleanup",
      "Status": "Enabled",
      "Expiration": {"Days": 7},
      "Filter": {"Prefix": ""}
    }]
  }'
```

---

## Step 8 — Redis Setup (Job Queue)

**Local (development):**
```bash
docker run -d -p 6379:6379 redis:7
```

**AWS (production):** Use ElastiCache for Redis — create a cluster in the same VPC as your EC2 worker and API server, then update `REDIS_URL` in `config.py` to the ElastiCache endpoint.

---

## Step 9 — Deploy to EC2

**API Server (t3.medium is fine):**
```bash
# On EC2 instance
git clone https://github.com/your-org/film-secure.git
cd film-secure
pip install -r backend/requirements.txt

# Set environment variables
export S3_BUCKET=film-secure-videos
export REDIS_URL=redis://your-elasticache-endpoint:6379/0
export AWS_DEFAULT_REGION=ap-southeast-1

# Run with gunicorn for production
pip install gunicorn
gunicorn backend.main:app -w 4 -k uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000
```

**Worker (use a GPU instance — g4dn.xlarge or g5.xlarge):**
```bash
# On GPU EC2 instance
pip install -r backend/requirements.txt

# Copy FILM model checkpoint to instance or pull from S3
aws s3 cp s3://film-secure-videos/models/film_net.pt /opt/ml/model/

python -m backend.worker
```

---

## Step 10 — (Optional) SageMaker Pipeline Integration

If you want to use AWS SageMaker for inference instead of a plain EC2 worker, replace the `run_film_inference(...)` call in `worker.py` with a SageMaker endpoint invocation:

```python
import boto3, json

sagemaker_runtime = boto3.client("sagemaker-runtime", region_name="ap-southeast-1")

def invoke_sagemaker_endpoint(s3_input_key, job_params):
    payload = {
        "s3_input_key":   s3_input_key,
        "interp_factor":  job_params["interp_factor"],
        "quality":        job_params["quality"],
        "recursion_depth":job_params["recursion_depth"],
    }
    response = sagemaker_runtime.invoke_endpoint(
        EndpointName="film-secure-endpoint",         # your SageMaker endpoint name
        ContentType="application/json",
        Body=json.dumps(payload),
    )
    return json.loads(response["Body"].read())
```

Deploy your FILM model to SageMaker using the Model Registry entry created by your MLflow + SageMaker Pipelines training run.

---

## API Contract Summary

| Endpoint | Method | Request | Response |
|---|---|---|---|
| `/api/upload` | POST | `multipart/form-data`: `file`, `interp_factor`, `quality`, `recursion_depth` | `{ "job_id": "uuid" }` |
| `/api/job/{job_id}` | GET | — | `{ "status", "progress", "message", "result" }` |
| `/api/download/{job_id}` | GET | — | `{ "download_url": "https://s3-presigned-url" }` |

**Job status values:** `queued` → `preprocessing` → `inference` → `exporting` → `done` / `failed`

---

## Quick-Start Checklist

- [ ] Create S3 bucket `film-secure-videos`
- [ ] Launch Redis (local Docker or ElastiCache)
- [ ] Run `uvicorn backend.main:app` on your API server
- [ ] Fill in your FILM model checkpoint in `ml/film_inference.py`
- [ ] Run `python -m backend.worker` on your GPU EC2 instance
- [ ] Set `API_BASE_URL` in `film-secure-frontend.html`
- [ ] Open `film-secure-frontend.html` in a browser and test an upload
