from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import BaseModel, Field


class ImageEntry(BaseModel):
    image_id: str
    filename: str
    annotation_filename: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    sha256: str = Field(min_length=64, max_length=64)


class SplitManifest(BaseModel):
    dataset: Literal["VisDrone2019-DET-val"] = "VisDrone2019-DET-val"
    seed: int = 42
    eval_count: int
    calib_count: int
    sha256_intersection_count: int
    manifest_root_hash: str
    eval: list[ImageEntry]
    calib: list[ImageEntry]


def compute_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def _compute_root_hash(
    eval_entries: list[ImageEntry], calib_entries: list[ImageEntry]
) -> str:
    payload = {
        "eval": [(e.filename, e.sha256) for e in eval_entries],
        "calib": [(e.filename, e.sha256) for e in calib_entries],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(canonical).hexdigest()
