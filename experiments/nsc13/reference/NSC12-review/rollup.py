"""Tabulate the same fixed candidate and the same family of baselines for every row."""

import numpy as np
from recheck import read, dump
from statistics import median


def pct(before, after):
    return round(100.0 * (before - after) / before, 5)


def main():
    streams = read("streams")
    fs = {r["asset"]: r for r in read("full_asset")}
    detail = []
    for a, r in fs.items():
        rows = [v for v in streams if v["asset"] == a]
        m = min(
            (v for v in rows if v["codec"] == "meshopt_v1"),
            key=lambda v: int(v["total_B"]),
        )
        b = next(v for v in rows if v["tag"] == "pathB_raw_planes_zstd")
        opt = min(rows, key=lambda v: int(v["total_B"]))
        before = int(m["total_B"])
        after = int(b["total_B"])
        attr = int(r["other_attr_zstd_B"])
        tex = int(r["textures_B"])
        detail.append(
            dict(
                asset=a,
                split=r["split"],
                mo_tag=m["tag"],
                mo_B=before,
                b_B=after,
                saved_B=before - after,
                saved_pct=pct(before, after),
                attr_B=attr,
                tex_B=tex,
                geom_pct=pct(before + attr, after + attr),
                static_proxy_pct=pct(before + attr + tex, after + attr + tex),
                best_stream=opt["tag"],
                best_B=int(opt["total_B"]),
                b_decode_py_ms=b["decode_ms"],
            )
        )
    dump("fixed_path", detail)
    groups = []
    for key in [
        "all",
        "unseen",
        "unseen_without_chess",
        "unseen_without_chess_foil",
        "all_without_chess",
        "dev",
        "unseen_no_new_degenerates_or_flips",
    ]:
        sub = detail
        if key.startswith("unseen"):
            sub = [r for r in sub if r["split"] == "unseen"]
        if key.endswith("flips"):
            safe = {
                r["name"]
                for r in read("assets")
                if int(r["q16_flips"]) == 0 and int(r["q16_new_deg"]) == 0
            }
            sub = [r for r in sub if r["asset"] in safe]
        if "without_chess" in key:
            sub = [r for r in sub if r["asset"] != "ABeautifulGame"]
        if "foil" in key:
            sub = [r for r in sub if r["asset"] != "foil"]
        if key == "dev":
            sub = [r for r in sub if r["split"] == "dev"]
        total = lambda col: sum(r[col] for r in sub)
        m, b, attr, tex, opt = map(total, ["mo_B", "b_B", "attr_B", "tex_B", "best_B"])
        groups.append(
            dict(
                group=key,
                assets=len(sub),
                wins=sum(r["saved_B"] > 0 for r in sub),
                mo_B=m,
                b_B=b,
                saved_B=m - b,
                weighted_pct=pct(m, b),
                median_pct=round(median(r["saved_pct"] for r in sub), 4),
                worst_pct=min(r["saved_pct"] for r in sub),
                geom_proxy_pct=pct(m + attr, b + attr),
                static_proxy_B=m + attr + tex,
                static_proxy_pct=pct(m + attr + tex, b + attr + tex),
                best_any_stream_B=opt,
                all_tags_headroom_pct=pct(b, opt),
                with_mo_fallback_saved_pct=pct(
                    m, sum(min(r["mo_B"], r["b_B"]) for r in sub)
                ),
            )
        )
    dump("aggregate", groups)
    samples = read("gpu_samples")
    gpu = []
    for r in read("runtime"):
        if r["kind"] != "local_aabb_raw" or int(r["wg"]) != 256:
            continue
        name = r["asset"]
        g = [
            float(s["gpu_kernel_ms"])
            for s in samples
            if s["asset"] == name and s["wg"] == r["wg"] and s["kind"] == r["kind"]
        ]
        assert len(g) == 51 and round(float(np.median(g)), 5) == float(
            r["gpu_kernel_p50_ms"]
        )
        base = next(s for s in read("cpu_vs_gpu") if s["asset"] == name)
        gpu.append(
            dict(
                asset=name,
                verts=r["vertices"],
                samples=len(g),
                kernel_median_ms=round(median(g), 6),
                kernel_p95_ms=round(float(np.percentile(g, 95)), 6),
                preparation_ms=r["prep_ms"],
                separate_upload_ms=r["upload_ms"],
                one_draw_after_resident_ibo_ms=r["first_draw_ms"],
                omitted_ibo_B=int(base["faces"]) * 12,
                position_input_B=r["gpu_input_B"],
                gpu_pos_output_B=r["gpu_out_vbo_B"],
                check_buffer_B=int(base["vertices"]) * 16,
                shader_q16_mismatches=r["q16_mismatches"],
            )
        )
    dump("gpu_boundaries", gpu)


if __name__ == "__main__":
    main()
