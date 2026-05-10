"""conftest for pytest fixtures shared across tests."""

import sys
from pathlib import Path

# Add repo root so `import server.main` resolves
def pytest_configure(config):
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root))
