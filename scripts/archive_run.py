#!/usr/bin/env python3
"""Archive one split's eval run, so the split can be run again (C33.2).

    python -m scripts.archive_run --name groq-run1 --split calibration --dry-run
    python -m scripts.archive_run --name groq-run1 --split calibration

Moves (never deletes) everything a re-run would otherwise collide with or be
contaminated by, into results/archive/<name>/ at the same relative paths:

  records + judgments   results/eval/<config>/<split>/ for every config,
                        and results/eval/_live/B2/<split>/
  fitted artefacts      results/sufficiency_recalibration.json,
                        results/eval/B3/tau.json, results/eval/AV/policy.json
  reports               results/calibration_report.*, results/metrics_<split>.*,
                        results/spot_check_<split>.md
  checkpoints (local)   results/eval/checkpoints.sqlite*, and _live's — a re-run
                        starts threads at a0 again, and would RESUME the archived
                        run's finished threads if their checkpoints remained

The prompt cache stays: since C33.2 its keys include the provider, so a
DeepInfra run cannot be answered from Groq's entries, and Groq's entries stay
valid for anything that re-reads the archived run. Refuses to overwrite an
existing archive.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
EVAL = RESULTS / "eval"
CONFIGS = ("agent", "B0", "B1", "B2", "B3", "AV", "A1", "A2", "A3", "A4", "A5")


def targets(split: str, results: Path = RESULTS) -> list[Path]:
    ev = results / "eval"
    paths = [ev / c / split for c in CONFIGS] + [ev / "_live" / "B2" / split]
    if split == "calibration":
        paths += [results / "sufficiency_recalibration.json", ev / "B3" / "tau.json",
                  ev / "AV" / "policy.json", results / "calibration_report.md",
                  results / "calibration_report.json"]
    paths += [results / f"metrics_{split}.md", results / f"metrics_{split}.json",
              results / f"spot_check_{split}.md"]
    for db_dir in (ev, ev / "_live"):
        paths += sorted(db_dir.glob("checkpoints.sqlite*")) if db_dir.exists() else []
    return [p for p in paths if p.exists()]


def archive(name: str, split: str, results: Path = RESULTS, *, dry_run: bool = False,
            reason: str = "") -> list[tuple[Path, Path]]:
    dest_root = results / "archive" / name
    if dest_root.exists():
        raise SystemExit(f"refused: {dest_root} exists — choose another --name")
    moves = [(p, dest_root / p.relative_to(results)) for p in targets(split, results)]
    if dry_run:
        return moves
    for src, dst in moves:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
    dest_root.mkdir(parents=True, exist_ok=True)
    (dest_root / "ARCHIVED.md").write_text(
        f"# Archived run: {name}\n\nSplit: {split}\nArchived: "
        f"{datetime.now().isoformat(timespec='seconds')}\nReason: {reason or '—'}\n\n"
        + "\n".join(f"- {src.relative_to(results)}" for src, _ in moves) + "\n")
    return moves


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", required=True, choices=["calibration", "test"])
    ap.add_argument("--reason", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    moves = archive(args.name, args.split, dry_run=args.dry_run, reason=args.reason)
    for src, dst in moves:
        print(f"{'would move' if args.dry_run else 'moved'}  {src.relative_to(ROOT)}  ->  "
              f"{dst.relative_to(ROOT)}")
    print(f"{len(moves)} path(s){' (dry run: nothing moved)' if args.dry_run else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
