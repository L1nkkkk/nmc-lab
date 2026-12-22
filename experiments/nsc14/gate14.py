"""Frozen near-field screening. Separate eligibility from rate comparisons."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def gate(folder):
    run = read(folder/"run.json")
    view = read(folder/"gallery"/"manifest.json")
    check = read(folder/"audit.json")
    with (folder/"surface.csv").open(encoding="utf8") as f:
        geom = list(csv.DictReader(f))
    report = []
    for mode in check["sections"]:
        fail = []
        near = [r for r in geom if r["mode"] == mode and int(r["level"]) == (0 if mode == "full" else 2)]
        frames = [r for r in view["rows"] if r["mode"] == mode]
        if not near:
            fail.append("missing_surface")
        if len(near) < 2 or any(int(r["samples_per_direction"]) < 50000 for r in near):
            fail.append("insufficient_pose_or_samples")
        if mode != "full" and not run["carrier_ok"]:
            fail.append("carrier_over_10pct")
        worst = max([float(r[k]) for r in near for k in ("ref_to_rec_p99_ppm", "rec_to_ref_p99_ppm")]
                    or [float("inf")])
        if worst > 1000:
            fail.append("surface_p99")
        if any(max(float(r["ref_to_rec_angle_mean"]), float(r["rec_to_ref_angle_mean"])) > 5
               for r in near):
            fail.append("normal")
        sequence = [r for r in geom if r["mode"] == mode]
        if any(int(r["reversed_vs_planar"]) or int(r["degenerate"]) for r in sequence):
            fail.append("reversal_or_degenerate")
        if mode not in ("flat", "full") and any(not int(r["moved"]) for r in near):
            fail.append("no_displacement")
        if mode != "full" and {int(r["level"]) for r in sequence} != {0, 1, 2}:
            fail.append("missing_lod")
        if not any(x["mode"] == mode for x in check["clean_process"]):
            fail.append("needs_replay")
        if run["args"]["res"] < (4096 if view["asset"].startswith("Whirlwind") else 1024):
            fail.append("texture_resolution")
        if view["asset"].startswith("Whirlwind") and len(run["groups"]) != 9:
            fail.append("material_coverage")
        for ch in ("pbr", "clay", "color", "tex_only"):
            rows = [r for r in frames if r["channel"] == ch]
            if len(rows) < 3 or any(r["width"] < 3840 or r["height"] < 2160 for r in rows):
                fail.append("missing_4k_"+ch)
            elif not all(r["screen_pass"] for r in rows) or mean(r["psnr_db"] for r in rows) < 32:
                fail.append(ch+"_quality")
        rec = [r for r in frames if r["channel"] == "pbr"]
        report.append(dict(mode=mode, stream_B=(folder/(mode+".n14")).stat().st_size,
                           near_worst_p99_ppm=round(worst, 2),
                           min_pbr_roi_db=min((r["roi_psnr_db"] for r in rec), default=None),
                           precheck="FAIL" if fail else "PASS", flags="|".join(fail)))
    with (folder/"screen.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(report[0]))
        w.writeheader()
        w.writerows(report)
    print("Near-field precheck:", sum(r["precheck"] == "PASS" for r in report), "/", len(report))
    print("See screen.csv. A passing screen still needs seam, animation and matched-rate checks.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, type=Path)
    gate(p.parse_args().run)
