"""Sum actual file sizes first, then compute percentages. Positive means smaller."""

import csv
from pathlib import Path
from statistics import median

OUT = Path(__file__).resolve().parent


def rows(name):
    with (OUT / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def main():
    result = []

    def add(scope, part, base, cand, exclude=None):
        sub = [r for r in part if r["asset"] != exclude]
        a = [int(r[base]) for r in sub]
        b = [int(r[cand]) for r in sub]
        rate = lambda x, y: 100 * (1 - y / x)
        result.append(
            dict(
                group=scope,
                exclude=exclude or "",
                control=base,
                test=cand,
                n=len(sub),
                wins=sum(x > y for x, y in zip(a, b)),
                ties=sum(x == y for x, y in zip(a, b)),
                baseline_B=sum(a),
                candidate_B=sum(b),
                saved_B=sum(a) - sum(b),
                saved_pct=round(rate(sum(a), sum(b)), 5),
                median_pct=round(median([rate(x, y) for x, y in zip(a, b)]), 5),
            )
        )

    p = rows("position_dict")
    f = rows("fresh_test")
    t = rows("table_rans")
    assert (len(p), len(f), len(t)) == (13, 8, 20)
    for r in rows("recheck"):
        assert all(
            r[c] == "True"
            for c in ["q16_exact_both", "cyclic_faces_exact_both", "asset_table_match"]
        )
    for key, g, base in [
        ("original", p, "best_stream_B"),
        ("original_unseen", [r for r in p if r["split"] == "unseen"], "best_stream_B"),
        ("additional", f, "best_control_B"),
    ]:
        for c in ("pathB_B", base):
            add(key, g, c, "dict_mpara_B")
            add(
                key, g, c, "dict_mpara_B", "SciFiHelmet" if g is f else "ABeautifulGame"
            )
    for key, g in [
        ("original_12", [r for r in t if r["split"] != "additional"]),
        ("additional_8", [r for r in t if r["split"] == "additional"]),
        ("all_20", t),
    ]:
        for r in g:
            r["min_table_B"] = min(int(r["static_B"]), int(r["ctx32_B"]))
        for c in ["static_B", "ctx32_B", "min_table_B", "best_trad_incl_tables_B"]:
            add(key, g, c, "learned_B")
            if key == "additional_8":
                add(key, g, c, "learned_B", "ToyCar")
    with (OUT / "summary.csv").open("w", newline="", encoding="utf8") as file:
        w = csv.DictWriter(file, list(result[0]))
        w.writeheader()
        w.writerows(result)


if __name__ == "__main__":
    main()
