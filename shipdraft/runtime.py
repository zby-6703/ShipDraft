"""Shared numerical settings and atomic artifact writes."""
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch

SEED = 3408
ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
DATA = Path.home() / "data" / "shipdraft"
DEFAULT_WEIGHTS = ROOT / "checkpoints" / "draft_perception_seg.pt"
COCO = ROOT / "checkpoints" / "pretrained" / "rf-detr-seg-nano.pt"


def configure(seed=SEED, threads=4):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.mha.set_fastpath_enabled(False)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)
