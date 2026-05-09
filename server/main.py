#!/usr/bin/env python3
"""AI Music Stemming Service - FastAPI Server"""

import asyncio
import io
import logging
import os
import shutil
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse


try:
    from demucs_mlx import api
    from demucs_mlx.mlx_registry import MLX_MODEL_REGISTRY
    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False
    print("Warning: demucs_mlx not available")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("demucs-mlx-server")

CONFIG = {
    "host": os.getenv("DEMUCS_MLX_HOST", "0.0.0.0"),
    "port": int(os.getenv("DEMUCS_MLX_PORT", "8000")),
    "default_model": os.getenv("DEMUCS_MLX_MODEL", "htdemucs"),
    "workers": int(os.getenv("DEMUCS_MLX_WORKERS", "1")),
    "upload_dir": Path(os.getenv("DEMUCS_MLX_UPLOAD_DIR", "/tmp/demucs-mlx-uploads")),
    "output_dir": Path(os.getenv("DEMUCS_MLX_OUTPUT_DIR", "/tmp/demucs-mlx-outputs")),
    "max_upload_size_mb": int(os.getenv("DEMUCS_MLX_MAX_UPLOAD_SIZE_MB", "500")),
}

class JobStatus:
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

@dataclass
class StemInfo:
    name: str
    filename: str
    path: Path
    size_bytes: int

@dataclass
class SeparationJob:
    job_id: str
    status: str
    input_file: Path
    output_dir: Optional[Path] = None
    stems: List[StemInfo] = field(default_factory=list)
    error: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    completed_at: Optional[datetime] = None
    model: str = CONFIG["default_model"]
    options: Dict = field(default_factory=dict)

class JobManager:
    def __init__(self):
        self.jobs: Dict[str, SeparationJob] = {}
        self.executor = ThreadPoolExecutor(max_workers=CONFIG["workers"])
    
    def create_job(self, input_file: Path, model: str, options: Dict) -> SeparationJob:
        job_id = str(uuid.uuid4())
        job = SeparationJob(job_id=job_id, status=JobStatus.PENDING, input_file=input_file, model=model, options=options)
        self.jobs[job_id] = job
        logger.info(f"Created job {job_id} for {input_file}")
        return job
    
    def get_job(self, job_id: str) -> Optional[SeparationJob]:
        return self.jobs.get(job_id)
    
    def list_jobs(self, status: Optional[str] = None) -> List[SeparationJob]:
        jobs = list(self.jobs.values())
        if status:
            jobs = [j for j in jobs if j.status == status]
        return jobs
    
    def delete_job(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if not job:
            return False
        try:
            if job.input_file.exists():
                job.input_file.unlink()
            if job.output_dir and job.output_dir.exists():
                shutil.rmtree(job.output_dir)
        except Exception as e:
            logger.warning(f"Error cleaning up job {job_id}: {e}")
        del self.jobs[job_id]
        return True

job_manager = JobManager()

def run_demucs_separation(job: SeparationJob) -> None:
    if not MLX_AVAILABLE:
        job.status = JobStatus.FAILED
        job.error = "Demucs-MLX not available"
        logger.error("Demucs-MLX not available")
        return
    
    try:
        job.status = JobStatus.PROCESSING
        logger.info(f"Starting separation for job {job.job_id}")
        
        output_dir = CONFIG["output_dir"] / job.job_id
        output_dir.mkdir(parents=True, exist_ok=True)
        job.output_dir = output_dir
        
        separator = api.Separator(
            model=job.model,
            shifts=job.options.get("shifts", 1),
            overlap=job.options.get("overlap", 0.25),
            split=not job.options.get("no_split", False),
            segment=job.options.get("segment"),
            seed=job.options.get("seed"),
            batch_size=job.options.get("batch_size", 8),
            progress=False,
        )
        
        logger.info(f"Separator initialized for job {job.job_id}")
        
        wav, sr = separator.separate_audio_file(str(job.input_file), return_mx=False)
        logger.info(f"Separation completed for job {job.job_id}")
        
        model_obj = separator._model
        
        for idx, name in enumerate(model_obj.sources):
            stem_path = output_dir / f"{name}.wav"
            stem_waveform = wav[idx]
            
            api.save_audio(
                stem_waveform,
                stem_path,
                samplerate=separator.samplerate,
                clip="rescale",
                bits_per_sample=16,
                as_float=False,
            )
            
            size = stem_path.stat().st_size
            stem = StemInfo(name=name, filename=f"{name}.wav", path=stem_path, size_bytes=size)
            job.stems.append(stem)
            logger.info(f"Saved stem {name}: {stem_path} ({size} bytes)")
        
        job.status = JobStatus.COMPLETED
        job.completed_at = datetime.now()
        logger.info(f"Job {job.job_id} completed with {len(job.stems)} stems")
        
    except Exception as e:
        job.status = JobStatus.FAILED
        job.error = str(e)
        logger.error(f"Job {job.job_id} failed: {e}", exc_info=True)

async def run_separation_async(job: SeparationJob) -> None:
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(job_manager.executor, run_demucs_separation, job)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Demucs-MLX Server")
    CONFIG["upload_dir"].mkdir(parents=True, exist_ok=True)
    CONFIG["output_dir"].mkdir(parents=True, exist_ok=True)
    yield
    logger.info("Shutting down Demucs-MLX Server")
    job_manager.executor.shutdown(wait=True)

app = FastAPI(title="AI Music Stemming Service", description="Network-accessible music stem separation using Demucs-MLX", version="1.0.0", lifespan=lifespan)

@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": "1.0.0", "models_available": len(get_available_models()) if MLX_AVAILABLE else 0, "active_jobs": len(job_manager.list_jobs())}

@app.get("/models")
async def list_models_handler():
    models = get_available_models()
    return {"models": [{"name": k, "description": v} for k, v in models.items()]}

@app.get("/models/{model_name}")
async def get_model_info(model_name: str):
    models = get_available_models()
    if model_name not in models:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
    model_info = MLX_MODEL_REGISTRY.get(model_name, {}) if MLX_AVAILABLE else {}
    sources = model_info.get("sources", ["drums", "bass", "other", "vocals"])
    return {"name": model_name, "description": models[model_name], "sources": sources}

@app.post("/separate")
async def separate_audio(
    file: UploadFile = File(...),
    model: str = Form(default=CONFIG["default_model"]),
    segment: Optional[float] = Form(default=None),
    overlap: Optional[float] = Form(default=None),
    shifts: Optional[int] = Form(default=None),
    seed: Optional[int] = Form(default=None),
    batch_size: int = Form(default=8),
    no_split: bool = Form(default=False),
):
    max_size = CONFIG["max_upload_size_mb"] * 1024 * 1024
    job_id = str(uuid.uuid4())
    upload_path = CONFIG["upload_dir"] / f"{job_id}_{file.filename}"
    
    try:
        content = await file.read()
        if len(content) > max_size:
            raise HTTPException(status_code=413, detail=f"File too large. Maximum size: {CONFIG['max_upload_size_mb']}MB")
        upload_path.write_bytes(content)
        logger.info(f"Saved upload to {upload_path} ({len(content)} bytes)")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to save upload: {e}")
        raise HTTPException(status_code=500, detail="Failed to process upload")
    
    options = {"segment": segment, "overlap": overlap, "shifts": shifts, "seed": seed, "batch_size": batch_size, "no_split": no_split}
    job = job_manager.create_job(upload_path, model, options)
    await run_separation_async(job)
    
    stems_info = [{"name": stem.name, "filename": stem.filename, "size_bytes": stem.size_bytes, "download_url": f"/download/{job.job_id}/{stem.name}"} for stem in job.stems]
    return {"job_id": job.job_id, "status": job.status, "stems": stems_info, "error": job.error}

@app.get("/download/{job_id}/{stem_name}")
async def download_stem(job_id: str, stem_name: str):
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status == JobStatus.PROCESSING:
        raise HTTPException(status_code=202, detail="Job still processing")
    if job.status == JobStatus.FAILED:
        raise HTTPException(status_code=500, detail=f"Job failed: {job.error}")
    
    stem = next((s for s in job.stems if s.name == stem_name), None)
    if not stem or not stem.path.exists():
        raise HTTPException(status_code=404, detail=f"Stem '{stem_name}' not found")
    
    return FileResponse(path=stem.path, filename=stem.filename, media_type="audio/wav")

@app.get("/download-all/{job_id}")
async def download_all_stems(job_id: str):
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status == JobStatus.PROCESSING:
        raise HTTPException(status_code=202, detail="Job still processing")
    if job.status == JobStatus.FAILED:
        raise HTTPException(status_code=500, detail=f"Job failed: {job.error}")
    if not job.stems:
        raise HTTPException(status_code=404, detail="No stems available")
    
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for stem in job.stems:
            if stem.path.exists():
                zip_file.write(stem.path, arcname=stem.filename)
    zip_buffer.seek(0)
    
    return StreamingResponse(zip_buffer, media_type="application/zip", headers={"Content-Disposition": f"attachment; filename=stems_{job_id}.zip"})

@app.get("/jobs")
async def list_all_jobs(status: Optional[str] = Query(None)):
    jobs = job_manager.list_jobs(status=status)
    return {"jobs": [{"job_id": j.job_id, "status": j.status, "model": j.model, "created_at": j.created_at.isoformat(), "completed_at": j.completed_at.isoformat() if j.completed_at else None, "stems_count": len(j.stems), "error": j.error} for j in jobs]}

@app.get("/jobs/{job_id}")
async def get_job_status(job_id: str):
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job_id": job.job_id, "status": job.status, "model": job.model, "options": job.options, "created_at": job.created_at.isoformat(), "completed_at": job.completed_at.isoformat() if j.completed_at else None, "stems": [{"name": s.name, "filename": s.filename, "size_bytes": s.size_bytes, "download_url": f"/download/{job.job_id}/{s.name}"} for s in job.stems], "error": job.error}

@app.delete("/jobs/{job_id}")
async def delete_job(job_id: str):
    if not job_manager.delete_job(job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    return {"message": "Job deleted successfully"}

def get_available_models() -> Dict[str, str]:
    if not MLX_AVAILABLE:
        return {}
    models = {}
    for name, info in MLX_MODEL_REGISTRY.items():
        desc = info.get("description", "")
        if not desc:
            if "6s" in name:
                desc = "6-source HTDemucs"
            elif "ft" in name:
                desc = "Fine-tuned ensemble"
            elif "q" in name:
                desc = "Quantized model"
            else:
                desc = "Source separation model"
        models[name] = desc
    return models

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=CONFIG["host"], port=CONFIG["port"], workers=CONFIG["workers"])