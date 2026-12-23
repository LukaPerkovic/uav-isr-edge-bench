"""Hard legal gate: audit uv.lock + structured SPDX/Classifier metadata for AGPL/PML."""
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
PERMISSIVE_TOKENS = ("mit", "bsd", "apache", "psf", "isc", "mpl", "lgpl", "freetype")
RESTRICTED_TOKENS = ("agpl", "pml", "gpl-2", "gpl-3", "gplv2", "gplv3", "gnu general public license")


def _is_restricted_expression(expr: str) -> bool:
    low = expr.lower()
    # Strip LGPL and GCC runtime exception so they don't match plain "gpl"
    cleaned = low.replace("lgpl", "").replace("lesser general public", "")
    if "gcc-exception" in cleaned or "runtime library exception" in cleaned:
        return False
    # Dual-licensed with OR + a permissive choice -> legally permissive
    if " or " in cleaned and any(p in cleaned for p in PERMISSIVE_TOKENS):
        return False
    return any(tok in cleaned for tok in RESTRICTED_TOKENS)


def audit_lockfile(lock_path: Path) -> list[str]:
    names = re.findall(r'^name\s*=\s*"([^"]+)"', lock_path.read_text(encoding="utf-8"), flags=re.M)
    return [
        f"Forbidden package in uv.lock: {pkg}"
        for pkg in names
        if pkg.lower().replace("_", "-") in FORBIDDEN_PACKAGES
    ]


def audit_installed_metadata() -> list[str]:
    violations: list[str] = []
    for dist in importlib.metadata.distributions():
        name = (dist.metadata.get("Name") or "").lower().replace("_", "-")
        if name in FORBIDDEN_PACKAGES:
            violations.append(f"Forbidden installed package: {name}")

        # 1. Prefer PEP 639 License-Expression
        spdx = (dist.metadata.get("License-Expression") or "").strip()
        if spdx:
            if _is_restricted_expression(spdx):
                violations.append(f"Restricted SPDX in {name}: {spdx}")
            continue

        # 2. Fall back to structured OSI License Classifiers (ignore free-text License essays)
        lic_classifiers = [
            c for c in dist.metadata.get_all("Classifier", []) if c.startswith("License ::")
        ]
        if lic_classifiers:
            # Permissive if ANY classifier is permissive and NONE is AGPL/PML
            joined = " | ".join(lic_classifiers).lower()
            has_hard_block = "agpl" in joined or "affero" in joined or "pml" in joined
            has_permissive = any(p in joined for p in PERMISSIVE_TOKENS)
            if has_hard_block or (_is_restricted_expression(joined) and not has_permissive):
                violations.append(f"Restricted classifier in {name}: {joined}")
            continue

        # 3. Last resort: short single-line License header only (skip multi-KB bundled notices)
        short_lic = (dist.metadata.get("License") or "").strip()
        if short_lic and len(short_lic) <= 100 and _is_restricted_expression(short_lic):
            violations.append(f"Restricted License header in {name}: {short_lic}")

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

    print("PASS: Zero AGPL/PML/unexempted GPL contamination in uv.lock and active venv.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
