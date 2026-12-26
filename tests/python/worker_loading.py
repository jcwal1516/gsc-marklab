import importlib.util
from pathlib import Path

WORKERS = Path(__file__).resolve().parents[2] / "workers/python"


def load_worker(name):
    """Execute ``<name>.py`` as a fresh module on every call; nothing enters ``sys.modules``."""
    spec = importlib.util.spec_from_file_location(name, WORKERS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
