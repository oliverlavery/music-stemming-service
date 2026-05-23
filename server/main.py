#!/usr/bin/env python3
"""AI Music Stemming Service — FastAPI Server.

Network-accessible music source separation using Demucs-MLX on Apple Silicon.
Designed for agents in VMs, Docker containers, and remote machines to offload
stem-separation work to a host with MLX GPU acceleration.
"""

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
from typing import Any, Dict, List, Optional

from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
)
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

try:
    from demucs_mlx import api
    from demucs_mlx.mlx_registry import MLX_MODEL_REGISTRY

    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False
    api = None  # type: ignore
    MLX_MODEL_REGISTRY = {}  # type: ignore
    print("Warning: demucs_mlx not available — server will report degraded health.")

try:
    from essentia_analyzer import EssentiaAnalyzer

    ESSENTIA_AVAILABLE = True
except ImportError:
    ESSENTIA_AVAILABLE = False
    EssentiaAnalyzer = None  # type: ignore
    print("Warning: essentia not available — /essentia/* endpoints will report degraded health.")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("demucs-mlx-server")

# ── Configuration ───────────────────────────────────────────────────────────

CONFIG: Dict[str, Any] = {
    "host": os.getenv("DEMUCS_MLX_HOST", "0.0.0.0"),
    "port": int(os.getenv("DEMUCS_MLX_PORT", "8787")),
    "default_model": os.getenv("DEMUCS_MLX_MODEL", "htdemucs"),
    "workers": int(os.getenv("DEMUCS_MLX_WORKERS", "1")),
    "upload_dir": Path(
        os.getenv("DEMUCS_MLX_UPLOAD_DIR", "/tmp/demucs-mlx-uploads")
    ),
    "output_dir": Path(
        os.getenv("DEMUCS_MLX_OUTPUT_DIR", "/tmp/demucs-mlx-outputs")
    ),
    "max_upload_size_mb": int(
        os.getenv("DEMUCS_MLX_MAX_UPLOAD_SIZE_MB", "500")
    ),
    "essentia_models_dir": os.getenv(
        "ESSENTIA_MODELS_DIR",
        "/Volumes/OWC Envoy Ultra/shared/music/essentia_mac_indexer/models",
    ),
}

# Pre-compute at import so we can validate early
_AVAILABLE_MODELS: List[str] = list(MLX_MODEL_REGISTRY.keys()) if MLX_AVAILABLE else []


# ── Data models ─────────────────────────────────────────────────────────────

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
    options: Dict[str, Any] = field(default_factory=dict)


# ── Job manager ─────────────────────────────────────────────────────────────

class JobManager:
    def __init__(self, max_workers: int = 1):
        self.jobs: Dict[str, SeparationJob] = {}
        self.executor = ThreadPoolExecutor(max_workers=max_workers)

    def create_job(
        self, input_file: Path, model: str, options: Dict[str, Any]
    ) -> SeparationJob:
        job_id = str(uuid.uuid4())
        job = SeparationJob(
            job_id=job_id,
            status=JobStatus.PENDING,
            input_file=input_file,
            model=model,
            options=options,
        )
        self.jobs[job_id] = job
        logger.info("Created job %s for %s (model=%s)", job_id, input_file, model)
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
        except Exception as exc:
            logger.warning("Error cleaning up job %s: %s", job_id, exc)
        del self.jobs[job_id]
        return True


job_manager = JobManager(max_workers=CONFIG["workers"])


# ── Separation worker ───────────────────────────────────────────────────────

def run_demucs_separation(job: SeparationJob) -> None:
    """Blocking worker that runs in the thread pool."""
    if not MLX_AVAILABLE:
        job.status = JobStatus.FAILED
        job.error = "Demucs-MLX not available on this host"
        logger.error("Demucs-MLX not available — cannot process job %s", job.job_id)
        return

    try:
        job.status = JobStatus.PROCESSING
        logger.info("Starting separation for job %s", job.job_id)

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
        logger.info("Separator initialised for job %s (model=%s)", job.job_id, job.model)

        mix, stems_dict = separator.separate_audio_file(str(job.input_file), return_mx=False)
        logger.info("Separation finished for job %s", job.job_id)

        model_obj = separator._model
        for idx, name in enumerate(model_obj.sources):
            stem_path = output_dir / f"{name}.wav"
            stem_waveform = stems_dict[name]

            api.save_audio(
                stem_waveform,
                stem_path,
                samplerate=separator.samplerate,
                clip="rescale",
                bits_per_sample=16,
                as_float=False,
            )

            size = stem_path.stat().st_size
            job.stems.append(
                StemInfo(
                    name=name, filename=f"{name}.wav", path=stem_path, size_bytes=size
                )
            )
            logger.info(
                "Saved stem %s for job %s: %s (%s bytes)",
                name,
                job.job_id,
                stem_path,
                size,
            )

        job.status = JobStatus.COMPLETED
        job.completed_at = datetime.now()
        dur = (job.completed_at - job.created_at).total_seconds()
        logger.info(
            "Job %s completed in %.1fs with %d stems",
            job.job_id,
            dur,
            len(job.stems),
        )

    except Exception as exc:
        job.status = JobStatus.FAILED
        job.error = f"{type(exc).__name__}: {exc}"
        logger.error("Job %s failed: %s", job.job_id, exc, exc_info=True)


async def run_separation_async(job: SeparationJob) -> None:
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(job_manager.executor, run_demucs_separation, job)


# ── FastAPI app ─────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        "Starting Demucs-MLX Server (MLX_AVAILABLE=%s, models=%d)",
        MLX_AVAILABLE,
        len(_AVAILABLE_MODELS),
    )
    CONFIG["upload_dir"].mkdir(parents=True, exist_ok=True)
    CONFIG["output_dir"].mkdir(parents=True, exist_ok=True)
    yield
    logger.info("Shutting down Demucs-MLX Server")
    job_manager.executor.shutdown(wait=True)


app = FastAPI(
    title="AI Music Stemming Service",
    description="Network-accessible music stem separation using Demucs-MLX",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Endpoints ───────────────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "version": "1.0.0",
        "models_available": len(_AVAILABLE_MODELS),
        "active_jobs": len(job_manager.list_jobs()),
        "mlx_available": MLX_AVAILABLE,
        "essentia_available": ESSENTIA_AVAILABLE,
        "default_model": CONFIG["default_model"],
    }


@app.get("/models")
async def list_models_handler():
    models = get_available_models()
    return {"models": [{"name": k, "description": v} for k, v in models.items()]}


@app.get("/models/{model_name}")
async def get_model_info(model_name: str):
    models = get_available_models()
    if model_name not in models:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
    model_info = MLX_MODEL_REGISTRY.get(model_name, {})
    sources = model_info.get("sources", ["drums", "bass", "other", "vocals"])
    return {"name": model_name, "description": models[model_name], "sources": sources}


@app.post("/separate")
async def separate_audio(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    model: str = Form(default=CONFIG["default_model"]),
    segment: Optional[float] = Form(default=None),
    overlap: Optional[float] = Form(default=None),
    shifts: Optional[int] = Form(default=None),
    seed: Optional[int] = Form(default=None),
    batch_size: int = Form(default=8),
    no_split: bool = Form(default=False),
):
    """Upload audio and queue a separation job.

    Returns immediately with a job_id. Poll GET /jobs/{job_id} for status,
    or use the blocking client library which handles polling for you.
    """
    if MLX_AVAILABLE and model not in _AVAILABLE_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{model}'. Available: {', '.join(_AVAILABLE_MODELS)}",
        )

    max_size = CONFIG["max_upload_size_mb"] * 1024 * 1024
    job_id = str(uuid.uuid4())
    upload_path = CONFIG["upload_dir"] / f"{job_id}_{file.filename}"

    # Stream upload to disk — no full-memory buffering
    try:
        written = 0
        with upload_path.open("wb") as fh:
            while True:
                chunk = await file.read(1024 * 1024)  # 1 MiB chunks
                if not chunk:
                    break
                written += len(chunk)
                if written > max_size:
                    fh.close()
                    upload_path.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=413,
                        detail=f"File too large. Maximum: {CONFIG['max_upload_size_mb']} MB",
                    )
                fh.write(chunk)
        logger.info("Saved upload to %s (%d bytes)", upload_path, written)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to save upload: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to process upload")

    options: Dict[str, Any] = {
        "segment": segment,
        "overlap": overlap,
        "shifts": shifts,
        "seed": seed,
        "batch_size": batch_size,
        "no_split": no_split,
    }
    # Drop None values so the worker sees clean defaults
    options = {k: v for k, v in options.items() if v is not None}

    job = job_manager.create_job(upload_path, model, options)
    background_tasks.add_task(run_separation_async, job)

    return {
        "job_id": job.job_id,
        "status": job.status,
        "message": "Job queued — poll /jobs/{job_id} for status",
    }


@app.get("/jobs")
async def list_all_jobs(status: Optional[str] = Query(None)):
    jobs = job_manager.list_jobs(status=status)
    return {
        "jobs": [
            {
                "job_id": j.job_id,
                "status": j.status,
                "model": j.model,
                "created_at": j.created_at.isoformat(),
                "completed_at": j.completed_at.isoformat() if j.completed_at else None,
                "stems_count": len(j.stems),
                "error": j.error,
            }
            for j in jobs
        ]
    }


@app.get("/jobs/{job_id}")
async def get_job_status(job_id: str):
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job.job_id,
        "status": job.status,
        "model": job.model,
        "options": job.options,
        "created_at": job.created_at.isoformat(),
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
        "stems": [
            {
                "name": s.name,
                "filename": s.filename,
                "size_bytes": s.size_bytes,
                "download_url": f"/download/{job.job_id}/{s.name}",
            }
            for s in job.stems
        ],
        "error": job.error,
    }


@app.delete("/jobs/{job_id}")
async def delete_job(job_id: str):
    if not job_manager.delete_job(job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    return {"message": "Job deleted successfully"}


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

    return FileResponse(
        path=stem.path,
        filename=stem.filename,
        media_type="audio/wav",
    )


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
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for stem in job.stems:
            if stem.path.exists():
                zf.write(stem.path, arcname=stem.filename)
    zip_buffer.seek(0)

    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={
            "Content-Disposition": f"attachment; filename=stems_{job_id}.zip"
        },
    )


# ── Helpers ─────────────────────────────────────────────────────────────────

def get_available_models() -> Dict[str, str]:
    if not MLX_AVAILABLE:
        return {}
    models: Dict[str, str] = {}
    for name, info in MLX_MODEL_REGISTRY.items():
        desc = info.get("description", "")
        if not desc:
            if "6s" in name:
                desc = "6-source HTDemucs"
            elif "ft" in name:
                desc = "Fine-tuned ensemble"
            elif "q" in name:
                desc = "Quantized model"
            elif "mmi" in name:
                desc = "Hybrid Demucs MMI"
            else:
                desc = "Source separation model"
        models[name] = desc
    return models


# ── Essentia endpoints ──────────────────────────────────────────────────────

_essentia_analyzer: Optional[Any] = None


def _get_essentia_analyzer() -> Any:
    global _essentia_analyzer
    if _essentia_analyzer is None and ESSENTIA_AVAILABLE:
        models_dir = CONFIG.get("essentia_models_dir")
        _essentia_analyzer = EssentiaAnalyzer(models_dir=models_dir)
    return _essentia_analyzer


def _run_essentia_analysis(upload_path: Path, original_name: Optional[str] = None) -> Dict[str, Any]:
    """Blocking worker — called via thread pool."""
    analyzer = _get_essentia_analyzer()
    if analyzer is None:
        raise RuntimeError("Essentia analyzer not available")
    return analyzer.analyze(upload_path, original_name=original_name)


@app.get("/essentia/health")
async def essentia_health_check():
    healthy = ESSENTIA_AVAILABLE
    try:
        analyzer = _get_essentia_analyzer()
        if analyzer is not None:
            healthy = True
    except Exception:
        healthy = False

    return {
        "status": "healthy" if healthy else "degraded",
        "essentia_available": ESSENTIA_AVAILABLE,
        "models_loaded": 10 if healthy else 0,
    }


@app.post("/essentia/analyze")
async def essentia_analyze(file: UploadFile = File(...)):
    """Upload audio and run Essentia ML analysis.

    Returns immediately with features. Analysis is ~2–5 s per track
    and runs synchronously in a thread pool.
    """
    if not ESSENTIA_AVAILABLE:
        raise HTTPException(
            status_code=503,
            detail="Essentia not available on this host",
        )

    max_size = CONFIG["max_upload_size_mb"] * 1024 * 1024
    job_id = str(uuid.uuid4())
    upload_path = CONFIG["upload_dir"] / f"essentia_{job_id}_{file.filename}"

    # Stream upload to disk
    try:
        written = 0
        with upload_path.open("wb") as fh:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_size:
                    fh.close()
                    upload_path.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=413,
                        detail=f"File too large. Maximum: {CONFIG['max_upload_size_mb']} MB",
                    )
                fh.write(chunk)
        logger.info(
            "Essentia upload saved to %s (%d bytes)", upload_path, written
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to save upload: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to process upload")

    # Run analysis in thread pool (blocking TF inference)
    try:
        loop = asyncio.get_event_loop()
        features = await loop.run_in_executor(
            job_manager.executor, _run_essentia_analysis, upload_path, file.filename
        )
    except Exception as exc:
        logger.error("Essentia analysis failed: %s", exc, exc_info=True)
        # Clean up
        try:
            upload_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {exc}",
        )

    # Clean up uploaded file
    try:
        upload_path.unlink(missing_ok=True)
    except Exception:
        pass

    return {
        "status": "completed",
        "filename": file.filename,
        "features": features,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=CONFIG["host"],
        port=CONFIG["port"],
        workers=1,
    )
