"""SDRNet · predict。"""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from archive.runner import main

    main("C03", "predict")
