"""Each staged run uses its own frozen copy of the protocol."""

import json
from pathlib import Path

CONFIG = json.loads(Path("config/experiment.json").read_text())
BASE = CONFIG["baseline"]
QUALITY = CONFIG["quality"]


def passed(d, border, nonman):
    geometry = bool(
        d["p99"] <= QUALITY["p99_ppm"]
        and d["angle"] <= QUALITY["angle_deg"]
        and d["nonman"] <= nonman
        and d["border"] == border
        and all(d[k] == 0 for k in ("flips", "new_pairs", "newdeg", "splits"))
    )

    def image(prefix):
        return bool(
            geometry
            and d["n_p95"] <= QUALITY["normal_p95_deg"]
            and d[prefix + "iou"] >= QUALITY["min_iou"]
            and d[prefix + "worst"] >= QUALITY["min_view_db"]
            and d[prefix + "db"] >= QUALITY["mean_db"]
        )

    return geometry, image(""), image("unseen_")
