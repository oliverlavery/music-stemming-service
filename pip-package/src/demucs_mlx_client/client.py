"""demucs-mlx-client: Python client for the Demucs-MLX remote music stem separation service."""

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

try:
    import httpx
except ImportError as exc:
    raise ImportError(
        "httpx is required. Install with: pip install demucs-mlx-client[cli]"
    ) from exc

from .exceptions import (
    DemucsMLXError,
    JobFailedError,
    NetworkError,
    ServerError,
    ValidationError,
)

__all__ = [
    "DemucsMLXClient",
    "StemResult",
    "SeparationResult",
]

DEFAULT_BASE_URL = os.getenv("DEMUCS_MLX_SERVER_URL", "http://localhost:8787")


@dataclass(frozen=True)
class StemResult:
    name: str
    filename: str
    size_bytes: int
    download_url: str

    def __repr__(self) -> str:
        return f"StemResult(name={self.name!r}, size_bytes={self.size_bytes})"


@dataclass(frozen=True)
class SeparationResult:
    job_id: str
    status: str
    model: str
    stems: List[StemResult]
    error: Optional[str]
    created_at: Optional[str] = None
    completed_at: Optional[str] = None

    def __repr__(self) -> str:
        return (
            f"SeparationResult(job_id={self.job_id!r}, status={self.status!r}, "
            f"stems={len(self.stems)})"
        )


class DemucsMLXClient:
    """Synchronous client for the Demucs-MLX music stem separation service.

    Parameters
    ----------
    base_url : str, optional
        Root URL of the Demucs-MLX server.  Falls back to the environment
        variable ``DEMUCS_MLX_SERVER_URL`` and finally ``http://localhost:8000``.
    timeout : float
        Request timeout in seconds.

    Example
    -------
    >>> client = DemucsMLXClient("http://192.168.1.50:8000")
    >>> result = client.separate("song.mp3", output_dir="./stems")
    """

    def __init__(self, base_url: Optional[str] = None, timeout: float = 600.0):
        self._base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self._timeout = timeout
        self._client = httpx.Client(base_url=self._base_url, timeout=timeout)

    # ── helpers ────────────────────────────────────────────────────────────

    def _get_json(self, endpoint: str) -> Dict[str, Any]:
        try:
            r = self._client.get(endpoint)
        except httpx.NetworkError as exc:
            raise NetworkError(f"Cannot reach {self._base_url}: {exc}") from exc
        self._raise_on_error(r)
        return r.json()

    @staticmethod
    def _raise_on_error(r: httpx.Response) -> None:
        if r.status_code < 400:
            return
        detail = ""
        try:
            body = r.json()
            detail = body.get("detail", json.dumps(body))
        except Exception:
            detail = r.text or r.reason_phrase
        if r.status_code >= 500:
            raise ServerError(f"{r.status_code}: {detail}")
        if r.status_code == 422:
            raise ValidationError(f"{r.status_code}: {detail}")
        raise DemucsMLXError(f"{r.status_code}: {detail}")

    # ── resource methods ───────────────────────────────────────────────────

    def server_health(self) -> Dict[str, Any]:
        """Return server health and version JSON."""
        return self._get_json("/health")

    def list_models(self) -> Dict[str, str]:
        """Return a mapping of ``{model_name: description}``."""
        data = self._get_json("/models")
        items = data.get("models", data)  # tolerate both shapes
        if isinstance(items, list):
            return {item["name"]: item.get("description", "") for item in items}
        return items  # type: ignore[return-value]

    def model_info(self, model_name: str) -> Dict[str, Any]:
        """Return metadata for a specific model."""
        return self._get_json(f"/models/{quote(model_name, safe='')}")

    # ── separation APIs ────────────────────────────────────────────────────

    def separate(
        self,
        path: str,
        *,
        output_dir: Optional[str] = None,
        model: Optional[str] = None,
        shifts: Optional[int] = None,
        overlap: Optional[float] = None,
        segment: Optional[float] = None,
        seed: Optional[int] = None,
        batch_size: Optional[int] = None,
        no_split: bool = False,
        poll_interval: float = 2.0,
        wait: bool = True,
    ) -> SeparationResult:
        """Upload an audio file and run stem separation.

        By default this blocks until the job is **completed** (or fails) and
        optionally downloads the resulting stems into *output_dir*.

        Parameters
        ----------
        path : str
            Local path to the audio file.
        output_dir : str, optional
            Directory to save stems into.  If omitted, stems are not downloaded.
        model : str, optional
            Demucs model name (htdemucs, htdemucs_6s, …).
        shifts, overlap, segment, seed, batch_size, no_split
            Passed through to the separator.
        poll_interval : float
            Seconds between status polls when ``wait=False`` is used.
        wait : bool
            If ``False``, return as soon as the upload is accepted and the server
            starts processing.  The caller must then poll ``status()`` manually.

        Returns
        -------
        SeparationResult
        """
        local_path = Path(path).expanduser().resolve()
        if not local_path.is_file():
            raise ValidationError(f"Audio file not found: {path}")

        files: Dict[str, Any] = {
            "file": (local_path.name, local_path.read_bytes())
        }
        data: Dict[str, Any] = {}
        for key, val in {
            "model": model,
            "segment": segment,
            "overlap": overlap,
            "shifts": shifts,
            "seed": seed,
            "batch_size": batch_size,
            "no_split": no_split,
        }.items():
            if val is not None:
                data[key] = val

        try:
            r = self._client.post("/separate", data=data, files=files)
        except httpx.NetworkError as exc:
            raise NetworkError(f"Cannot reach {self._base_url}: {exc}") from exc
        self._raise_on_error(r)
        body = r.json()
        job_id = body["job_id"]

        if not wait:
            # Server returns pending/processing immediately; synthesise a result
            return SeparationResult(
                job_id=job_id,
                status=body["status"],
                model=model or "unknown",
                stems=[],
                error=None,
            )

        # Poll until complete / failed
        while body["status"] not in ("completed", "failed"):
            time.sleep(poll_interval)
            try:
                r = self._client.get(f"/jobs/{job_id}")
            except httpx.NetworkError as exc:
                raise NetworkError(f"Cannot reach {self._base_url}: {exc}") from exc
            self._raise_on_error(r)
            body = r.json()

        if body["status"] == "failed":
            raise JobFailedError(
                f"Job {job_id} failed: {body.get('error', 'unknown error')}"
            )

        result = self._result_from_json(body)
        if output_dir:
            self.download_stems(result, output_dir)
        return result

    def status(self, job_id: str) -> SeparationResult:
        """Fetch the current status of a previously submitted job."""
        body = self._get_json(f"/jobs/{quote(job_id, safe='')}")
        return self._result_from_json(body)

    def list_jobs(
        self, status_filter: Optional[str] = None
    ) -> List[SeparationResult]:
        """List all jobs known to the server."""
        endpoint = "/jobs"
        if status_filter:
            endpoint += f"?status={quote(status_filter, safe='')}"
        data = self._get_json(endpoint)
        items = data.get("jobs", [])
        return [self._result_from_json(item) for item in items]

    def delete_job(self, job_id: str) -> None:
        """Delete a job and its stored files on the server."""
        r = self._client.delete(f"/jobs/{quote(job_id, safe='')}")
        self._raise_on_error(r)

    # ── download helpers ───────────────────────────────────────────────────

    def download_stem(
        self,
        result_or_job_id: str,
        stem_name: str,
        dest_dir: Optional[str] = None,
        dest_path: Optional[str] = None,
    ) -> Path:
        """Download a single stem."""
        if dest_path:
            out = Path(dest_path).expanduser()
        else:
            d = Path(dest_dir or ".").expanduser()
            d.mkdir(parents=True, exist_ok=True)
            out = d / f"{stem_name}.wav"

        r = self._client.get(
            f"/download/{quote(result_or_job_id, safe='')}/{quote(stem_name, safe='')}",
            timeout=self._timeout,
        )
        self._raise_on_error(r)
        out.write_bytes(r.content)
        return out

    def download_stems(
        self, result: SeparationResult, dest_dir: str
    ) -> List[Path]:
        """Download every stem from a completed :class:`SeparationResult`."""
        d = Path(dest_dir).expanduser()
        d.mkdir(parents=True, exist_ok=True)
        paths: List[Path] = []
        for stem in result.stems:
            url = stem.download_url
            # url is relative, so we need to use the raw path
            parts = url.lstrip("/").split("/")
            if len(parts) >= 3 and parts[0] == "download":
                job_id = parts[1]
                stem_name = parts[2]
            else:
                job_id = result.job_id
                stem_name = stem.name
            out = d / f"{stem_name}.wav"
            r = self._client.get(
                f"/download/{job_id}/{quote(stem_name, safe='')}",
                timeout=self._timeout,
            )
            self._raise_on_error(r)
            out.write_bytes(r.content)
            paths.append(out)
        return paths

    def download_all_zip(self, job_id: str, dest_path: str) -> Path:
        """Download a zip of all stems."""
        out = Path(dest_path).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        r = self._client.get(
            f"/download-all/{quote(job_id, safe='')}",
            timeout=self._timeout,
        )
        self._raise_on_error(r)
        out.write_bytes(r.content)
        return out

    # ── internal ───────────────────────────────────────────────────────────

    @staticmethod
    def _result_from_json(body: Dict[str, Any]) -> SeparationResult:
        stems = [
            StemResult(
                name=s["name"],
                filename=s["filename"],
                size_bytes=s["size_bytes"],
                download_url=s["download_url"],
            )
            for s in body.get("stems", [])
        ]
        return SeparationResult(
            job_id=body["job_id"],
            status=body["status"],
            model=body.get("model", "unknown"),
            stems=stems,
            error=body.get("error"),
            created_at=body.get("created_at"),
            completed_at=body.get("completed_at"),
        )
