"""
app.py  -  FastAPI backend for Deepfake Detection
Endpoints:
  POST /predict          Upload video -> CViT2 + AI-generated detection
  GET  /xai-video/{id}   Stream Grad-CAM heatmap video
  GET  /health           Liveness probe
"""

import os
import re
import sys
import shutil
import subprocess
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Query, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

BASE_DIR   = Path(__file__).parent.resolve()
CVIT_DIR   = (BASE_DIR / ".." / "cvit").resolve()
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTS  = {".mp4", ".avi", ".mov", ".mpeg"}
MAX_UPLOAD_MB = 200

app = FastAPI(title="Deepfake Detection API - CViT2 + ViT", version="3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _parse_output(stdout: str):
    """
    Parse cvit_prediction.py stdout.
    Returns: (label, confidence, elapsed, ai_label, ai_confidence, ai_fake_votes, ai_real_votes)
    """
    label          = None
    confidence     = None
    elapsed        = None
    ai_label       = None
    ai_confidence  = None
    ai_fake_votes  = None
    ai_real_votes  = None

    # CViT2 prediction
    m = re.search(r"Prediction:\s+([0-9.]+)\s+(FAKE|REAL)", stdout)
    if m:
        confidence = float(m.group(1))
        label      = m.group(2)

    # AI detection
    m = re.search(r"AI-Detection:\s+([0-9.]+)\s+(\w+)", stdout)
    if m:
        ai_confidence = float(m.group(1))
        ai_label      = m.group(2)

    # AI votes
    m = re.search(r"AI-Votes:\s+(\d+)\s+fake\s*/\s*(\d+)\s+real", stdout)
    if m:
        ai_fake_votes = int(m.group(1))
        ai_real_votes = int(m.group(2))

    # Elapsed time
    m = re.search(r"---\s+([0-9.]+)\s+seconds\s+---", stdout)
    if m:
        elapsed = float(m.group(1))

    return label, confidence, elapsed, ai_label, ai_confidence, ai_fake_votes, ai_real_votes


def _video_stream(path: Path, request_range):
    file_size  = path.stat().st_size
    start, end = 0, file_size - 1

    if request_range:
        m = re.match(r"bytes=(\d+)-(\d*)", request_range)
        if m:
            start = int(m.group(1))
            end   = int(m.group(2)) if m.group(2) else file_size - 1

    end    = min(end, file_size - 1)
    length = end - start + 1
    status = 206 if request_range else 200

    headers = {
        "Content-Range":  f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges":  "bytes",
        "Content-Length": str(length),
        "Content-Type":   "video/mp4",
        "Cache-Control":  "no-cache, no-store, must-revalidate",
    }

    def _iter():
        CHUNK     = 1024 * 256
        remaining = length
        with open(path, "rb") as f:
            f.seek(start)
            while remaining > 0:
                data = f.read(min(CHUNK, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    return status, headers, _iter


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict_video(
    file:    UploadFile = File(...),
    explain: bool       = Query(False),
):
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(400, f"Unsupported file type '{ext}'.")

    job_id     = str(uuid.uuid4())
    job_dir    = UPLOAD_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    video_path = job_dir / f"input{ext}"

    try:
        with open(video_path, "wb") as buf:
            shutil.copyfileobj(file.file, buf)
    finally:
        await file.close()

    size_mb = video_path.stat().st_size / (1024 ** 2)
    if size_mb > MAX_UPLOAD_MB:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(413, f"Video exceeds {MAX_UPLOAD_MB} MB limit.")

    cmd = [
        sys.executable,
        "cvit_prediction.py",
        "--p", str(job_dir),
        "--f", "10",
        "--n", "cvit2",
    ]
    if explain:
        cmd.append("--explain")

    proc = subprocess.run(
        cmd,
        cwd=str(CVIT_DIR),
        capture_output=True,
        text=True,
        timeout=600,   # increased to 10 min - ViT model download on first run
    )

    print("=" * 50)
    print("STDOUT:\n", proc.stdout)
    if proc.stderr:
        print("STDERR:\n", proc.stderr[-2000:])
    print("=" * 50)

    if proc.returncode != 0:
        raise HTTPException(500, "Prediction script error. Check server logs.")

    label, confidence, elapsed, ai_label, ai_confidence, ai_fake_votes, ai_real_votes = _parse_output(proc.stdout)

    if label is None:
        raise HTTPException(500, "Could not parse prediction output.")

    return JSONResponse({
        "label":          label,
        "confidence":     round(confidence, 4),
        "time_taken_sec": round(elapsed, 3) if elapsed else None,
        "job_id":         job_id if explain else None,
        # AI detection results
        "ai_label":       ai_label,
        "ai_confidence":  round(ai_confidence, 4) if ai_confidence else None,
        "ai_fake_votes":  ai_fake_votes,
        "ai_real_votes":  ai_real_votes,
    })


@app.get("/xai-video/{job_id}")
def stream_xai_video(job_id: str, range: str = None):
    if not re.fullmatch(r"[0-9a-f\-]{36}", job_id):
        raise HTTPException(400, "Invalid job_id.")

    video_path = UPLOAD_DIR / job_id / "xai_video.mp4"
    if not video_path.exists():
        raise HTTPException(404, "Heatmap video not found.")

    status, headers, generator = _video_stream(video_path, range)
    return StreamingResponse(generator(), status_code=status, headers=headers)