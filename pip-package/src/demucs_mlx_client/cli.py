#!/usr/bin/env python3
"""demucs-mlx-remote — CLI for the Demucs-MLX music stem separation service.

Usage examples::

    # Separate one track
    $ demucs-mlx-remote song.mp3

    # Custom model and output directory
    $ demucs-mlx-remote song.mp3 -o ./stems -n htdemucs_6s

    # Health-check the server
    $ demucs-mlx-remote --health-check

    # List available models
    $ demucs-mlx-remote --list-models

Environment variables
---------------------
DEMUCS_MLX_SERVER_URL
    Base URL of the remote server (default: http://localhost:8787)
DEMUCS_MLX_SERVER_HOST
    Shorthand host (default: localhost)
DEMUCS_MLX_SERVER_PORT
    Shorthand port (default: 8787)
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Sequence


try:
    import tqdm
except ImportError:
    tqdm = None  # type: ignore[assignment]

from .client import DemucsMLXClient, DEFAULT_BASE_URL
from .exceptions import DemucsMLXError


def _make_url(args: argparse.Namespace) -> str:
    """Resolve the effective server URL."""
    env_url = os.getenv("DEMUCS_MLX_SERVER_URL")
    host = args.host or os.getenv("DEMUCS_MLX_SERVER_HOST", "localhost")
    port = args.port or int(os.getenv("DEMUCS_MLX_SERVER_PORT", "8787"))
    return env_url or f"http://{host}:{port}"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="demucs-mlx-remote",
        description="Remote client for Demucs-MLX music stem separation.",
    )
    p.add_argument(
        "input",
        nargs="?",
        help="Audio file to separate (mp3, wav, flac, etc.)",
    )
    p.add_argument(
        "-o", "--output",
        default="./stems",
        help="Output directory for stems (default: ./stems)",
    )
    p.add_argument(
        "-n", "--model",
        default=None,
        help="Demucs model name (default: server default)",
    )
    p.add_argument(
        "--host",
        default=None,
        help="Server host",
    )
    p.add_argument(
        "--port",
        type=int,
        default=None,
        help="Server port",
    )
    # separator overrides
    sep = p.add_argument_group("Separation options (sent to server)")
    sep.add_argument("--shifts", type=int, default=None,
                     help="Number of random shifts (higher = better quality, slower)")
    sep.add_argument("--overlap", type=float, default=None,
                     help="Overlap between segments")
    sep.add_argument("--segment", type=float, default=None,
                     help="Segment length in seconds")
    sep.add_argument("--seed", type=int, default=None,
                     help="Random seed")
    sep.add_argument("--batch-size", type=int, default=None,
                     help="Batch size for processing")
    sep.add_argument("--no-split", action="store_true",
                     help="Disable chunk splitting")

    # commands that don't require a file
    cmds = p.add_argument_group("Info commands")
    cmds.add_argument("--health-check", action="store_true",
                      help="Check server health and exit")
    cmds.add_argument("--list-models", action="store_true",
                      help="List available models and exit")
    cmds.add_argument(
        "--job-status",
        metavar="JOB_ID",
        default=None,
        help="Check status of a job by ID",
    )
    cmds.add_argument(
        "--download-zip",
        metavar="JOB_ID",
        default=None,
        help="Download all stems as a zip for a completed job",
    )
    cmds.add_argument(
        "--download-dest",
        default=".",
        help="Destination for --download-zip (default: current dir)",
    )

    # misc
    p.add_argument("--no-wait", action="store_true",
                   help="Return immediately after uploading; don't wait for completion")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="Print debug info")
    return p


def _print_health(client: DemucsMLXClient) -> int:
    try:
        data = client.server_health()
        print(f"Server:     {data.get('status', 'unknown')}")
        print(f"Version:    {data.get('version', 'unknown')}")
        print(f"Models:     {data.get('models_available', 'unknown')}")
        print(f"Active jobs: {data.get('active_jobs', 'unknown')}")
        return 0
    except DemucsMLXError as exc:
        print(f"Health check failed: {exc}", file=sys.stderr)
        return 1


def _print_models(client: DemucsMLXClient) -> int:
    try:
        models = client.list_models()
        if not models:
            print("No models reported by server.")
            return 0
        print(f"{'Model':<20} Description")
        print("-" * 40)
        for name, desc in sorted(models.items()):
            print(f"{name:<20} {desc}")
        return 0
    except DemucsMLXError as exc:
        print(f"Failed to list models: {exc}", file=sys.stderr)
        return 1


def _print_job_status(client: DemucsMLXClient, job_id: str) -> int:
    try:
        result = client.status(job_id)
        print(f"Job ID:    {result.job_id}")
        print(f"Status:    {result.status}")
        print(f"Model:     {result.model}")
        if result.stems:
            print(f"Stems:     {len(result.stems)}")
            for s in result.stems:
                print(f"  - {s.name:12s} {s.size_bytes:>12,} bytes")
        if result.error:
            print(f"Error:     {result.error}")
        return 0 if result.status == "completed" else 1
    except DemucsMLXError as exc:
        print(f"Job status check failed: {exc}", file=sys.stderr)
        return 1


def _download_zip(client: DemucsMLXClient, job_id: str, dest: str) -> int:
    try:
        out = client.download_all_zip(job_id, dest)
        print(f"Downloaded to: {out}")
        return 0
    except DemucsMLXError as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1


def _separate(client: DemucsMLXClient, args: argparse.Namespace) -> int:
    path = Path(args.input).expanduser()
    if not path.is_file():
        print(f"File not found: {path}", file=sys.stderr)
        return 2

    kwargs = {"_output_dir": args.output}
    for key in ("model", "shifts", "overlap", "segment", "seed", "batch_size", "no_split", "no_wait"):
        val = getattr(args, key, None)
        if val is not None and not (isinstance(val, bool) and not val):
            kwargs[key] = val

    wait = not kwargs.pop("no_wait", False)
    kwargs["output_dir"] = kwargs.pop("_output_dir")

    if wait:
        print(f"Uploading {path.name} …")
    else:
        print(f"Uploading {path.name} (non-blocking) …")

    show_spinner = wait and tqdm is not None

    try:
        if show_spinner:
            # tqdm for upload → process → download pipeline
            result = client.separate(str(path), wait=wait, **kwargs)
        else:
            result = client.separate(str(path), wait=wait, **kwargs)
    except DemucsMLXError as exc:
        print(f"Separation failed: {exc}", file=sys.stderr)
        return 1

    if not wait:
        print(f"Job submitted — ID: {result.job_id}")
        print(f"Poll status with: demucs-mlx-remote --job-status {result.job_id}")
        return 0

    print(f"Done! " + (f"Stems saved to {args.output}/" if os.listdir(args.output) else "(no stems?)"))
    for s in result.stems:
        print(f"  [{s.name:12s}] {s.size_bytes:>12,} bytes")
    return 0


def main(argv: Sequence[str] = sys.argv[1:]) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    url = _make_url(args)
    if args.verbose:
        print(f"Server URL: {url}")
    client = DemucsMLXClient(url)

    if args.health_check:
        return _print_health(client)
    if args.list_models:
        return _print_models(client)
    if args.job_status:
        return _print_job_status(client, args.job_status)
    if args.download_zip:
        return _download_zip(client, args.download_zip, args.download_dest)

    if not args.input:
        parser.print_help()
        return 2

    return _separate(client, args)


if __name__ == "__main__":
    sys.exit(main())
