"""Check that the course shows EVERY line of the project at least once.

Each lesson displays code with literal calls like ``show("bpe/tokenizer.py", 55, 72)``
and ``show_cell("notebooks/run_on_colab.ipynb", 3)``. This script collects those
calls from all course notebooks and reports every non-blank line (or notebook
cell) that no lesson shows.

    python course/check_coverage.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Everything a learner should see: all project code, configs and repo files.
TARGETS = sorted(
    [p for p in ROOT.rglob("*.py") if not any(part in {"course", ".venv", "venv", "workdir"} for part in p.parts)]
    + list((ROOT / "configs").rglob("*.yaml"))
    + [ROOT / f for f in ("requirements.txt", ".gitignore", "pytest.ini", "LICENSE")]
)
NOTEBOOKS = [ROOT / "notebooks" / "run_on_colab.ipynb"]

SHOW = re.compile(r'show\(\s*"([^"]+)"\s*,\s*(\d+)\s*,\s*(\d+)\s*\)')
SHOW_CELL = re.compile(r'show_cell\(\s*"([^"]+)"\s*,\s*(\d+)\s*\)')


def collect() -> tuple[dict[str, set[int]], dict[str, set[int]]]:
    lines, cells = defaultdict(set), defaultdict(set)
    for nb in sorted((ROOT / "course").rglob("*.ipynb")):
        for cell in json.loads(nb.read_text(encoding="utf-8"))["cells"]:
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            for path, a, b in SHOW.findall(src):
                lines[path].update(range(int(a), int(b) + 1))
            for path, i in SHOW_CELL.findall(src):
                cells[path].add(int(i))
    return lines, cells


def main() -> int:
    shown_lines, shown_cells = collect()
    missing_total = 0
    for path in TARGETS:
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8").splitlines()
        missing = [i for i, line in enumerate(text, 1) if line.strip() and i not in shown_lines.get(rel, set())]
        if missing:
            missing_total += len(missing)
            ranges, start = [], missing[0]
            for prev, cur in zip(missing, missing[1:] + [None]):
                if cur != prev + 1:
                    ranges.append(f"{start}-{prev}" if start != prev else f"{start}")
                    start = cur
            print(f"✗ {rel}: {len(missing)} lines not shown: {', '.join(ranges)}")
        else:
            print(f"✓ {rel}")
    for nb in NOTEBOOKS:
        rel = nb.relative_to(ROOT).as_posix()
        n = len(json.loads(nb.read_text(encoding="utf-8"))["cells"])
        missing = sorted(set(range(n)) - shown_cells.get(rel, set()))
        missing_total += len(missing)
        print(f"{'✓' if not missing else '✗'} {rel}" + (f": cells not shown {missing}" if missing else ""))
    print(f"\n{'All lines covered.' if not missing_total else f'{missing_total} lines/cells not covered.'}")
    return 0 if not missing_total else 1


if __name__ == "__main__":
    sys.exit(main())
