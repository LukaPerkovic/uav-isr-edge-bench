"""Hard legal gate: fail immediately on AGPL/PML contamination or forbidden packages."""
from __future__ import annotations

import importlib.metadata
import re
import sys
from pathlib import Path

FORBIDDEN_PACKAGES = {
    "ultralytics",
    "ultralytics-thop",
    "rfdetr-plus",
    "rfdetr_plus",
    "pynvml",  # deprecated wrapper; must use nvidia-ml-py
}
FORBIDDEN_LICENSE_TOKENS = ("agpl", "gpl-3", "gplv3", "gpl-2", "gplv2", "pml")


def audit_lockfile(lock_path: Path) -> list[str]:
    violations: list[str] = []
    text = lock_path.read_text(encoding="utf-8")
    names = re.findall(r'^name\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
    for pkg in names:
        norm = pkg.lower().replace("_", "-")
        if norm in FORBIDDEN_PACKAGES:
            violations.append(f"Forbidden package in uv.lock: {pkg}")
    return violations


def audit_installed_metadata() -> list[str]:
    violations: list[str] = []
    for dist in importlib.metadata.distributions():
        name = (dist.metadata.get("Name") or "").lower().replace("_", "-")
        if name in FORBIDDEN_PACKAGES:
            violations.append(f"Forbidden installed package: {name}")

        # Inspect both License field and License-Expression / Classifiers
        lic_blob = " ".join(
            filter(
                None,
                [
                    dist.metadata.get("License", ""),
                    dist.metadata.get("License-Expression", ""),
                    *dist.metadata.get_all("Classifier", []),
                ],
            )
        ).lower()

        # Ignore LGPL explicitly if encountered in system wheels; flag strong copyleft / PML
        cleaned = lic_blob.replace("lgpl", "").replace("lesser general public", "")
        for token in FORBIDDEN_LICENSE_TOKENS:
            if token in cleaned:
                violations.append(f"Restricted license token '{token}' in {name}: {lic_blob[:120]}")
                break
    return violations


def main() -> int:
    lock_path = Path("uv.lock")
    if not lock_path.exists():
        print("FAIL: uv.lock not found. Run `uv sync` first.", file=sys.stderr)
        return 1

    violations = audit_lockfile(lock_path) + audit_installed_metadata()
    if violations:
        print("HARD LEGAL GATE FAILED:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    print("PASS: Zero AGPL/PML contamination detected in uv.lock and active venv.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
