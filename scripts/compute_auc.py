#!/usr/bin/env python
import argparse
import json
import os
import re
from typing import List, Tuple


def _read_accuracy_from_summary(path: str) -> float:
    with open(path, "r", encoding="utf-8") as f:
        txt = f.read()
    m = re.search(r"Accuracy:\s*([0-9.]+)", txt)
    if not m:
        raise ValueError(f"No Accuracy found in summary: {path}")
    return float(m.group(1))


def _read_accuracy_from_jsonl(path: str) -> float:
    total = 0
    correct = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("unverified") is True:
                continue
            if "correct" not in obj:
                continue
            total += 1
            if obj.get("correct") is True:
                correct += 1
    if total == 0:
        raise ValueError(f"No verified rows in jsonl: {path}")
    return float(correct) / float(total)


def _parse_points(points: List[str]) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for p in points:
        if ":" not in p:
            raise ValueError(f"Point must be path:budget, got: {p}")
        path, b = p.rsplit(":", 1)
        path = path.strip()
        if not path:
            raise ValueError(f"Empty path in point: {p}")
        budget = float(b)
        if path.endswith(".jsonl"):
            acc = _read_accuracy_from_jsonl(path)
        else:
            acc = _read_accuracy_from_summary(path)
        out.append((budget, acc))
    out.sort(key=lambda x: x[0])
    return out


def _auc(points: List[Tuple[float, float]]) -> float:
    if len(points) < 2:
        raise ValueError("Need at least 2 points to compute AUC")
    area = 0.0
    for i in range(len(points) - 1):
        b0, a0 = points[i]
        b1, a1 = points[i + 1]
        area += 0.5 * (a0 + a1) * (b1 - b0)
    return float(area)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute AUC over accuracy-budget curve")
    parser.add_argument(
        "--points",
        nargs="+",
        required=True,
        help="List of path:budget pairs. Path can be summary.txt or jsonl",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Normalize AUC by (maxB-minB)",
    )
    args = parser.parse_args()

    points = _parse_points(args.points)
    area = _auc(points)
    min_b = points[0][0]
    max_b = points[-1][0]
    if args.normalize:
        area = area / max(1e-9, (max_b - min_b))

    print("Points (B, Acc):")
    for b, a in points:
        print(f"  {b:.3f}\t{a:.4f}")
    print(f"AUC: {area:.6f}")


if __name__ == "__main__":
    main()
