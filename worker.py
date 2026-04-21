"""
FILM-SECURE · Worker
=====================
This runs on the EC2 machine and processes video jobs from the Redis queue.
It picks up jobs, downloads the video from S3, runs FILM inference,
uploads the result, and updates the job status.
"""
import os
import json
import time
import logging

import redis
import boto3

from film_inferencer import FILMInferencer

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# ── Settings (set these as environment variables on EC2) ─────────────────────
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
S3_BUCKET  = os.getenv("S3_BUCKET",  "your-mlops-bucket")   # ← change this
AWS_REGION = os.getenv("AWS_REGION", "ap-southeast-1")
MODEL_PATH = os.getenv("MODEL_PATH", "models/pyramid_best.pth")
TEMP_DIR   = "/tmp/film_jobs"
os.makedirs(TEMP_DIR, exist_ok=True)

# ── Connect to Redis and S3 ───────────────────────────────────────────────────
r  = redis.Redis(host=REDIS_HOST, port=6379, decode_responses=True)
s3 = boto3.client("s3", region_name=AWS_REGION)

# ── Load FILM model once when worker starts ───────────────────────────────────
# (loading once is much faster than loading per job)
log.info("Loading FILM model — please wait...")
inferencer = FILMInferencer(MODEL_PATH)
log.info("Model ready. Listening for jobs...")


def update_status(job_id, status, progress=0, message="", extra=None):
    """Write current job status to Redis so FastAPI can return it to the frontend."""
    data = {
        "job_id":   job_id,
        "status":   status,
        "progress": progress,
        "message":  message,
        "result":   None,
    }
    if extra:
        data.update(extra)
    r.set(f"job:{job_id}", json.dumps(data), ex=7200)
    log.info(f"[{job_id}] {status} — {message}")


def process_job(job):
    """Handle one video enhancement job end-to-end."""
    job_id    = job["job_id"]
    s3_in     = job["s3_input_key"]
    s3_out    = s3_in.replace("uploads/", "enhanced/")

    # Temporary file paths on this EC2 machine
    local_in  = f"{TEMP_DIR}/{job_id}_input.mp4"
    local_out = f"{TEMP_DIR}/{job_id}_output.mp4"

    try:
        # ── Stage 1: Download video from S3 ──────────────────────────────────
        update_status(job_id, "preprocessing", 10, "Downloading video from S3...")
        s3.download_file(S3_BUCKET, s3_in, local_in)

        # ── Stage 2: Run FILM inference ───────────────────────────────────────
        update_status(job_id, "processing", 30, "Running FILM frame interpolation...")
        stats = inferencer.enhance_video(local_in, local_out)
        update_status(job_id, "processing", 80, "Inference complete. Uploading result...")

        # ── Stage 3: Upload enhanced video to S3 ─────────────────────────────
        s3.upload_file(
            local_out, S3_BUCKET, s3_out,
            ExtraArgs={"ContentType": "video/mp4"}
        )

        # ── Stage 4: Generate a download link (valid 1 hour) ─────────────────
        download_url = s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": S3_BUCKET, "Key": s3_out},
            ExpiresIn=3600
        )

        # ── Stage 5: Mark as completed ────────────────────────────────────────
        update_status(job_id, "completed", 100, "Enhancement complete!", extra={
            "result": {
                "download_url":            download_url,
                "original_fps":            stats["original_fps"],
                "enhanced_fps":            stats["enhanced_fps"],
                "interpolated_frames":     stats["interpolated_frames_added"],
                "resolution":              stats["resolution"],
            },
            "s3_output_key":  s3_out,
            "download_url":   download_url,
        })
        log.info(f"[{job_id}] ✅ Job complete!")

    except Exception as e:
        log.error(f"[{job_id}] ❌ Job failed: {e}")
        update_status(job_id, "failed", 0, f"Error: {str(e)}")

    finally:
        # Always delete temp files to avoid filling up the disk
        for path in [local_in, local_out]:
            if os.path.exists(path):
                os.remove(path)


# ── Main loop — runs forever, watching for new jobs ───────────────────────────
log.info(f"Worker started. Watching Redis queue 'film_jobs' on {REDIS_HOST}...")

while True:
    try:
        # BLPOP waits up to 10 seconds for a job, then loops again
        # This is more efficient than constantly hammering Redis
        result = r.blpop("film_jobs", timeout=10)
        if result:
            _, raw = result
            job = json.loads(raw)
            log.info(f"Picked up job: {job['job_id']}")
            process_job(job)

    except redis.ConnectionError:
        log.error("Lost Redis connection. Retrying in 5 seconds...")
        time.sleep(5)
    except Exception as e:
        log.error(f"Unexpected error: {e}")
        time.sleep(2)