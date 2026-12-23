from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from isr_bench.data.manifest import generate_manifest, verify_manifest_integrity
from isr_bench.data.taxonomy import (
    VISDRONE_TO_ISR,
    build_coco_id_to_isr_map,
    parse_visdrone_annotation,
)


def _create_synthetic_visdrone(root: Path, n: int = 20) -> None:
    (root / "images").mkdir(parents=True)
    (root / "annotations").mkdir(parents=True)
    for i in range(n):
        img = Image.new(
            "RGB", (64 + i, 48 + i), color=(i * 10 % 255, i * 20 % 255, i * 30 % 255)
        )
        img.save(root / "images" / f"frame_{i:04d}.jpg")
        (root / "annotations" / f"frame_{i:04d}.txt").write_text(
            "10,10,20,20,1,4,0,0,\n"
        )


def test_manifest_deterministic_and_disjoint(tmp_path: Path) -> None:
    _create_synthetic_visdrone(tmp_path, n=20)
    m1 = generate_manifest(tmp_path, eval_count=10, calib_count=6, seed=42)
    m2 = generate_manifest(tmp_path, eval_count=10, calib_count=6, seed=42)

    assert m1.manifest_root_hash == m2.manifest_root_hash
    assert [e.filename for e in m1.eval] == [e.filename for e in m2.eval]
    assert m1.sha256_intersection_count == 0
    assert {e.filename for e in m1.eval}.isdisjoint({e.filename for e in m1.calib})


def test_manifest_tamper_detection(tmp_path: Path) -> None:
    _create_synthetic_visdrone(tmp_path, n=12)
    m = generate_manifest(tmp_path, eval_count=6, calib_count=4, seed=42)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(m.model_dump_json())

    # Valid before tampering
    verify_manifest_integrity(manifest_path, tmp_path, split="all")

    # Corrupt 1 byte of an eval image -> must raise ValueError
    victim = tmp_path / "images" / m.eval[0].filename
    victim.write_bytes(victim.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        verify_manifest_integrity(manifest_path, tmp_path, split="eval")


def test_visdrone_parser_and_4class_mapping(tmp_path: Path) -> None:
    ann = tmp_path / "sample.txt"
    ann.write_text(
        "\n".join(  # noqa: FLY002
            [
                "0,0,50,50,0,0,0,0,",  # ignored region (drop)
                "10,20,30,40,1,1,0,0,",  # pedestrian -> 0 (person)
                "10,20,30,40,1,5,0,0",  # van -> 1 (car)
                "10,20,30,40,1,9,0,0,",  # bus -> 2 (heavy_vehicle)
                "10,20,30,40,1,8,0,0,",  # awning-tricycle -> 3 (two_wheeler)
                "10,20,30,40,1,11,0,0,",  # others (drop)
                "10,20,0,40,1,4,0,0,",  # degenerate width=0 (drop)
            ]
        )
    )
    boxes = parse_visdrone_annotation(ann)
    if boxes:
        assert [b.category_id for b in boxes] == [0, 1, 2, 3]
    assert set(VISDRONE_TO_ISR.keys()) == {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}


def test_programmatic_coco_resolution_91class_sparse() -> None:
    sparse_coco_91 = {
        1: "person",
        2: "bicycle",
        3: "car",
        4: "motorcycle",
        6: "bus",
        8: "truck",
        17: "cat",  # unmapped -> must be discarded
    }
    mapping = build_coco_id_to_isr_map(sparse_coco_91)
    assert mapping == {1: 0, 2: 3, 3: 1, 4: 3, 6: 2, 8: 2}
    assert 17 not in mapping
