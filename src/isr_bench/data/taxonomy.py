from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

# Canonical 4-class Tactical ISR Taxonomy (0-indexed)
ISR_CLASSES: dict[int, str] = {
    0: "person",
    1: "car",
    2: "heavy_vehicle",
    3: "two_wheeler",
}

# VisDrone2019-DET row category IDs -> ISR class ID
# Ignored explicitly: 0 (ignored regions), 11 (others)
VISDRONE_TO_ISR: dict[int, int] = {
    1: 0,  # pedestrian -> person
    2: 0,  # people -> person
    4: 1,  # car -> car
    5: 1,  # van -> car
    6: 2,  # truck -> heavy_vehicle
    9: 2,  # bus -> heavy_vehicle
    3: 3,  # bicycle -> two_wheeler
    7: 3,  # tricycle -> two_wheeler
    8: 3,  # awning-tricycle-> two_wheeler
    10: 3,  # motor -> two_wheeler
}

# Canonical COCO class name -> ISR class ID
COCO_NAME_TO_ISR: dict[str, int] = {
    "person": 0,
    "car": 1,
    "truck": 2,
    "bus": 2,
    "bicycle": 3,
    "motorcycle": 3,
}


@dataclass(frozen=True, slots=True)
class GroundTruthBox:
    x: float
    y: float
    w: float
    h: float
    category_id: int

    @property
    def area(self) -> float:
        return self.w * self.h


def parse_visdrone_annotation(ann_path: Path) -> list[GroundTruthBox] | None:
    """Parse VisDrone2019-DET txt annotation into 4-class Tactical ISR boxes"""
    boxes: list[GroundTruthBox] = []

    for raw_line in ann_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip(",")
        if not line:
            continue

        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            raise ValueError(
                f"Malformed VisDrone annotation row in {ann_path}: {raw_line!r}"
            )

        x, y, w, h = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
        score = int(parts[4])
        raw_category = int(parts[5])

        # Dropping ingored regions (cat=0 or score=0) and 'others' (cat=11)
        if score == 0 or raw_category not in VISDRONE_TO_ISR:
            continue

        if w <= 0.0 or h <= 0.0:
            continue

        boxes.append(
            GroundTruthBox(
                x=x, y=y, w=w, h=h, category_id=VISDRONE_TO_ISR[raw_category]
            )
        )

    return boxes


def build_coco_id_to_isr_map(coco_id_to_name: Mapping[int, str]) -> dict[int, int]:
    """ "Programmatically bind runtime model COCO label IDs -> 4-Class ISR IDs"""

    id_to_isr: dict[int, int] = {}
    matched_names: set[str] = set()

    for raw_id, raw_name in coco_id_to_name.items():
        norm_name = raw_name.strip().lower()
        if norm_name in COCO_NAME_TO_ISR:
            id_to_isr[int(raw_id)] = COCO_NAME_TO_ISR[norm_name]
            matched_names.add(norm_name)

    missing = set(COCO_NAME_TO_ISR.keys()) - matched_names
    if missing:
        raise KeyError(
            f"Model label map is missing required COCO classes {sorted(missing)}. "
            f"Sample keys: {list(coco_id_to_name.items())[:10]}"
        )

    return id_to_isr
