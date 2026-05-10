"""Tests for the FastAPI server."""

import io
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Import the app module directly after adjusting sys.path in conftest
from server.main import (
    CONFIG,
    JobStatus,
    app,
    get_available_models,
    job_manager,
)

# Reset job state before each test
@pytest.fixture(autouse=True)
def clean_jobs(tmp_path):
    # Patch dirs to tmp_path so tests don't pollute /tmp
    CONFIG["upload_dir"] = tmp_path / "uploads"
    CONFIG["output_dir"] = tmp_path / "outputs"
    CONFIG["upload_dir"].mkdir(parents=True, exist_ok=True)
    CONFIG["output_dir"].mkdir(parents=True, exist_ok=True)
    job_manager.jobs.clear()
    yield
    job_manager.jobs.clear()


client = TestClient(app)


# ── Health ──────────────────────────────────────────────────────────────────


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "healthy"
    assert "models_available" in data
    assert "mlx_available" in data


# ── Models ──────────────────────────────────────────────────────────────────


def test_list_models():
    r = client.get("/models")
    assert r.status_code == 200
    data = r.json()
    assert "models" in data
    assert isinstance(data["models"], list)


def test_model_info_known():
    r = client.get("/models/htdemucs")
    assert r.status_code == 200
    data = r.json()
    assert data["name"] == "htdemucs"
    assert "sources" in data


def test_model_info_unknown():
    r = client.get("/models/notamodel")
    assert r.status_code == 404


# ── Separation flow (with mocked Demucs) ────────────────────────────────────


def test_separate_endpoint_queues_job(monkeypatch, tmp_path):
    """We don't actually run Demucs — mock the worker."""
    called = {}

    async def fake_worker(job):
        called["job_id"] = job.job_id
        # Simulate success
        from server.main import JobStatus
        job.status = JobStatus.COMPLETED
        job.stems = []

    monkeypatch.setattr("server.main.run_separation_async", fake_worker)

    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt")

    r = client.post(
        "/separate",
        files={"file": ("song.wav", audio.read_bytes(), "audio/wav")},
        data={"model": "htdemucs"},
    )
    assert r.status_code == 200
    data = r.json()
    assert "job_id" in data
    assert data["status"] in ("pending", "processing", "completed")


def test_separate_rejects_unknown_model(tmp_path):
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF")
    r = client.post(
        "/separate",
        files={"file": ("song.wav", audio.read_bytes(), "audio/wav")},
        data={"model": "notamodel"},
    )
    assert r.status_code == 400


def test_separate_rejects_oversized_file(monkeypatch, tmp_path):
    monkeypatch.setitem(CONFIG, "max_upload_size_mb", 1)
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"x" * (2 * 1024 * 1024))  # 2 MiB
    r = client.post(
        "/separate",
        files={"file": ("song.wav", audio.read_bytes(), "audio/wav")},
    )
    assert r.status_code == 413


# ── Jobs CRUD ───────────────────────────────────────────────────────────────


def test_list_and_get_jobs():
    # Seed a fake job
    from server.main import SeparationJob
    job = SeparationJob(
        job_id="fake-1",
        status=JobStatus.PENDING,
        input_file=Path("/dev/null"),
        model="htdemucs",
    )
    job_manager.jobs["fake-1"] = job

    r = client.get("/jobs")
    assert r.status_code == 200
    assert r.json()["jobs"][0]["job_id"] == "fake-1"

    r = client.get("/jobs/fake-1")
    assert r.status_code == 200
    assert r.json()["job_id"] == "fake-1"


def test_get_job_not_found():
    assert client.get("/jobs/nope").status_code == 404


def test_delete_job():
    from server.main import SeparationJob
    job = SeparationJob(
        job_id="del-1",
        status=JobStatus.COMPLETED,
        input_file=Path("/dev/null"),
        model="htdemucs",
    )
    job_manager.jobs["del-1"] = job
    r = client.delete("/jobs/del-1")
    assert r.status_code == 200
    assert "del-1" not in job_manager.jobs


def test_delete_job_not_found():
    assert client.delete("/jobs/nope").status_code == 404


# ── Download ────────────────────────────────────────────────────────────────


def test_download_stem(tmp_path):
    from server.main import SeparationJob, StemInfo, JobStatus
    out = tmp_path / "outputs/job1"
    out.mkdir(parents=True)
    stem_path = out / "vocals.wav"
    stem_path.write_bytes(b"wavdata")

    job = SeparationJob(
        job_id="job1",
        status=JobStatus.COMPLETED,
        input_file=Path("/dev/null"),
        output_dir=out,
        model="htdemucs",
        stems=[StemInfo(name="vocals", filename="vocals.wav", path=stem_path, size_bytes=6)],
    )
    job_manager.jobs["job1"] = job

    r = client.get("/download/job1/vocals")
    assert r.status_code == 200
    assert r.content == b"wavdata"


def test_download_stem_processing():
    from server.main import SeparationJob, JobStatus
    job = SeparationJob(
        job_id="jp",
        status=JobStatus.PROCESSING,
        input_file=Path("/dev/null"),
        model="htdemucs",
    )
    job_manager.jobs["jp"] = job
    assert client.get("/download/jp/vocals").status_code == 202


def test_download_stem_failed():
    from server.main import SeparationJob, JobStatus
    job = SeparationJob(
        job_id="jf",
        status=JobStatus.FAILED,
        input_file=Path("/dev/null"),
        model="htdemucs",
        error="bad wav",
    )
    job_manager.jobs["jf"] = job
    assert client.get("/download/jf/vocals").status_code == 500


def test_download_all_stems(tmp_path):
    from server.main import SeparationJob, StemInfo, JobStatus
    out = tmp_path / "outputs/job2"
    out.mkdir(parents=True)
    for name in ("vocals", "drums"):
        (out / f"{name}.wav").write_bytes(b"d")

    job = SeparationJob(
        job_id="job2",
        status=JobStatus.COMPLETED,
        input_file=Path("/dev/null"),
        output_dir=out,
        model="htdemucs",
        stems=[
            StemInfo(name="vocals", filename="vocals.wav", path=out / "vocals.wav", size_bytes=1),
            StemInfo(name="drums", filename="drums.wav", path=out / "drums.wav", size_bytes=1),
        ],
    )
    job_manager.jobs["job2"] = job

    r = client.get("/download-all/job2")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/zip"
    z = zipfile.ZipFile(io.BytesIO(r.content))
    assert set(z.namelist()) == {"vocals.wav", "drums.wav"}
