#!/usr/bin/env python3
"""build_package.py — High-level build orchestrator.

Produces a deployable artifact that can be copied to VMs, containers, or
remote machines so they can run `demucs-mlx-remote` against this host.
"""

import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    repo = Path(__file__).resolve().parent
    pkg = repo / "pip-package"
    out = repo / "deploy"
    out.mkdir(exist_ok=True)

    print("==> Building Python wheel")
    subprocess.run(
        [sys.executable, "-m", "pip", "wheel", str(pkg), "--no-deps", "-w", str(out)],
        check=True,
    )

    wheel = sorted(out.glob("demucs_mlx_client-*.whl"))[-1]
    print(f"    {wheel.name}")

    print("\n==> Creating deploy archive")
    import tarfile
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "demucs-mlx-deploy"
        tmp.mkdir()

        # Wheel
        subprocess.run(["cp", str(wheel), str(tmp / wheel.name)], check=True)

        # Install script
        install = tmp / "install.sh"
        install.write_text(
            f"#!/bin/sh\n"
            f"set -e\n"
            f"pip install --no-deps '{wheel.name}'\n"
            f"echo 'Installed demucs-mlx-client'\n"
            f"echo 'Usage: demucs-mlx-remote --help'\n"
        )
        install.chmod(0o755)

        # README for the VM
        readme = tmp / "README-VM.md"
        readme_src = repo / "VM_PACKAGE_README.txt"
        if readme_src.exists() and readme_src.stat().st_size > 0:
            readme.write_text(readme_src.read_text())
        else:
            readme.write_text(
                "# Demucs-MLX Client Deployment\n\n"
                "1. Run `./install.sh` to install the client library.\n"
                "2. Set `DEMUCS_MLX_SERVER_URL=http://<HOST>:8000`\n"
                "3. Use `demucs-mlx-remote` or `from demucs_mlx_client import DemucsMLXClient`\n"
            )

        # Create tarball
        archive = out / "demucs-mlx-deploy.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            tf.add(tmp, arcname=tmp.name)

        print(f"    {archive}")

    print("\nDeploy this archive to VMs, then run:")
    print("  tar xzf demucs-mlx-deploy.tar.gz")
    print("  cd demucs-mlx-deploy && ./install.sh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
