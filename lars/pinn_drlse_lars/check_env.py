from __future__ import annotations

import importlib.util
import sys


def main() -> None:
    print(f"python: {sys.version}")
    for name in ["torch", "torchvision", "numpy", "PIL", "matplotlib", "tqdm", "cv2"]:
        ok = importlib.util.find_spec(name) is not None
        print(f"{name:12s}: {'OK' if ok else 'MISSING'}")

    try:
        import torch

        print(f"torch version: {torch.__version__}")
        print(f"cuda available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"cuda device: {torch.cuda.get_device_name(0)}")
    except Exception as exc:
        print(f"torch check failed: {exc}")


if __name__ == "__main__":
    main()
