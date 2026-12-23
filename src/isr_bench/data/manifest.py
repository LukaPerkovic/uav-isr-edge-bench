from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import BaseModel, Field


class ImageEntry(BaseModel):
    image_id: int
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


def generate_manifest(
    dataset_root: Path,
    eval_count: int = 200,
    calib_count: int = 128,
    seed: int = 42,
) -> SplitManifest:
    images_dir = dataset_root / "images"
    ann_dir = dataset_root / "annotations"
    if not images_dir.is_dir() or not ann_dir.is_dir():
        raise FileNotFoundError(
            f"Expected 'images/' and 'annotations/' inside {dataset_root}"
        )

    # Sort lexicographically BEFORE shuffling -> OS/filesystem-order independent determinism
    image_paths = sorted(
        p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    total_needed = eval_count + calib_count
    if len(image_paths) < total_needed:
        raise ValueError(
            f"Found {len(image_paths)} images, need at least {total_needed}."
        )

    # Verify annotation pairing upfront
    paired: list[tuple[Path, Path]] = []
    for img_path in image_paths:
        ann_path = ann_dir / f"{img_path.stem}.txt"
        if not ann_path.is_file():
            raise FileNotFoundError(
                f"Missing annotation file for {img_path.name}: {ann_path}"
            )
        paired.append((img_path, ann_path))

    rng = random.Random(seed)
    rng.shuffle(paired)

    selected = paired[:total_needed]
    eval_pairs = selected[:eval_count]
    calib_pairs = selected[eval_count:total_needed]

    def _build_entries(
        pairs: list[tuple[Path, Path]], start_id: int
    ) -> list[ImageEntry]:
        entries: list[ImageEntry] = []
        for idx, (img_path, ann_path) in enumerate(pairs, start=start_id):
            with Image.open(img_path) as im:
                width, height = im.size
            entries.append(
                ImageEntry(
                    image_id=idx,
                    filename=img_path.name,
                    annotation_filename=ann_path.name,
                    width=width,
                    height=height,
                    sha256=compute_sha256(img_path),
                )
            )
        return entries

    eval_entries = _build_entries(eval_pairs, start_id=1)
    calib_entries = _build_entries(calib_pairs, start_id=eval_count + 1)

    eval_hashes = {e.sha256 for e in eval_entries}
    calib_hashes = {e.sha256 for e in calib_entries}
    overlap = eval_hashes & calib_hashes
    if overlap:
        raise RuntimeError(
            f"Duplicate image content detected across eval/calib splits ({len(overlap)} colliding SHA256s)."
        )

    return SplitManifest(
        seed=seed,
        eval_count=len(eval_entries),
        calib_count=len(calib_entries),
        sha256_intersection_count=len(overlap),
        manifest_root_hash=_compute_root_hash(eval_entries, calib_entries),
        eval=eval_entries,
        calib=calib_entries,
    )


def verify_manifest_integrity(
    manifest_path: Path,
    dataset_root: Path,
    split: Literal["eval", "calib", "all"] = "eval",
) -> SplitManifest:
    """Hard runtime gate before benchmarking: validates root hash, disjointness, and file SHA256s."""
    manifest = SplitManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )

    # 1. Verify internal disjointness and root hash
    eval_hashes = {e.sha256 for e in manifest.eval}
    calib_hashes = {e.sha256 for e in manifest.calib}
    if eval_hashes & calib_hashes:
        raise ValueError(
            "Manifest integrity error: non-zero SHA256 intersection between eval and calib."
        )

    expected_root = _compute_root_hash(manifest.eval, manifest.calib)
    if manifest.manifest_root_hash != expected_root:
        raise ValueError(
            f"Manifest root hash mismatch: recorded={manifest.manifest_root_hash}, computed={expected_root}"
        )

    # 2. Verify on-disk file hashes
    targets = (
        manifest.eval
        if split == "eval"
        else manifest.calib
        if split == "calib"
        else (manifest.eval + manifest.calib)
    )
    images_dir = dataset_root / "images"
    for entry in targets:
        img_path = images_dir / entry.filename
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing manifest image on disk: {img_path}")
        actual = compute_sha256(img_path)
        if actual != entry.sha256:
            raise ValueError(
                f"SHA256 mismatch for {entry.filename}: expected={entry.sha256}, actual={actual}"
            )

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate deterministic VisDrone2019-DET-val mainfest."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Path to VisDrone2019-DET-val dataset",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("manifests/visdrone_w1_manifest.json")
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = generate_manifest(
        args.dataset_root, eval_count=200, calib_count=128, seed=args.seed
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")

    verify_manifest_integrity(args.output, args.dataset_root, split="all")
    print(
        f"Manifest written & verified: {args.output} | "
        f"eval={manifest.eval_count}, calib={manifest.calib_count}, "
        f"overlap={manifest.sha256_intersection_count}, root={manifest.manifest_root_hash[:12]}..."
    )


if __name__ == "__main__":
    main()
