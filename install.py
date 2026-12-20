"""Установите основные компоненты, а также, при необходимости, поддержку CUDA в текущей среде."""
from pathlib import Path
import subprocess
import sys


def install(filename):
    path = Path(__file__).resolve().with_name(filename)
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(path)], check=True)


if __name__ == "__main__":
    install("requirements.txt")
    try:
        from catboost.utils import get_gpu_device_count
        if get_gpu_device_count() > 0:
            install("requirements-cuda.txt")
        else:
            print("No CUDA device detected. CPU dependencies installed.")
    except (RuntimeError, OSError, subprocess.CalledProcessError, ImportError) as exc:
        print(f"Optional CUDA setup unavailable: {exc}. CPU dependencies installed.")
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
