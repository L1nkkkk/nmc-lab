"""Collapse repeated seeds of each case. Keep the raw metrics for auditing."""

import argparse
import csv
import statistics
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def summary(root):
    data = read(root / "metrics.csv")
    views = read(root / "views.csv") if (root / "views.csv").exists() else []
    for name in dict.fromkeys(r["case"] for r in data):
        r = [v for v in data if v["case"] == name]
        v = [w for w in views if w["case"] == name]
        result = {
            "case": name,
            "track": r[0]["track"],
            "seeds": len(r),
            "samples_per_direction": r[0]["n"],
        }
        for k in list(data[0])[4:]:
            result["median_" + k] = (
                statistics.median(float(z[k]) for z in r) if all(z[k] for z in r) else None
            )
        result.update(
            min_p99_ppm=min(float(z["p99_ppm"]) for z in r),
            max_p99_ppm=max(float(z["p99_ppm"]) for z in r),
            views=len(v),
        )
        for k, fn in [
            ("iou", statistics.mean),
            ("iou", min),
            ("overlap_depth_p99_ppm", statistics.mean),
        ]:
            result[fn.__name__ + "_" + k] = (
                fn(float(z[k]) for z in v) if v and all(z[k] for z in v) else None
            )
        result["mean_changed_pixels"] = (
            statistics.mean(int(z["miss_pixels"]) + int(z["extra_pixels"]) for z in v)
            if v
            else None
        )
        yield result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    rows = list(summary(root))
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as out:
        wr = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
