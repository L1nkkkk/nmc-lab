"""Train the per-asset model on CPU, serialize FP16, replay each NS12 stream from disk."""

import sys
import numpy as np
import gc
import hashlib
from pathlib import Path
from recheck import A, M, read, dump
import time
import tempfile
import torch
import stage_neural as S
import neural_nsc12 as NL


def main():
    torch.set_num_threads(1)
    mo = M.MeshOpt(Path(sys.argv[2]) if len(sys.argv) > 2 else None)
    streams = read("streams")
    rows = []
    for row in sorted(
        (
            r
            for r in read("learning")
            if r["method"] == "N1_mlp_per_asset" and r["seed"] == "17"
        ),
        key=lambda r: -int(r["vertices"]),
    ):
        name = row["asset"]
        print("Begin", name, flush=True)
        m = A.load_asset(name, offline=True)
        data = NL.extract_mpara_causal_dataset(
            m.pos, m.faces, mo, "gate_f", island_reset=True
        )
        mdl, mu, sd, train_s = NL.train_mag_mlp(
            data["feats"],
            data["mag_bins"],
            seed=17,
            epochs=35,
            hidden=16,
            layers=1,
            device="cpu",
        )
        weights, mdl, mu, sd = NL.serialize_and_reload_mlp(mdl, mu, sd, dtype="f2")
        X = data["feats"].reshape(-1, 12)
        batch = S._eval_mlp_probs(mdl, X, mu, sd)
        seq = S._eval_mlp_probs(mdl, X, mu, sd, batch3=True)
        diffs = int(
            np.any(
                NL._quantize_probs_12bit(batch) != NL._quantize_probs_12bit(seq),
                axis=-1,
            ).sum()
        )

        def packed(p):
            return S.pack_n1_disk_blob(mo, m, data, weights, p, is_amortized=False)[0]

        a, b = packed(batch), packed(seq)

        def replay(stream):
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "input.ns12"
                p.write_bytes(stream)
                t = time.perf_counter()
                try:
                    q2, s2, f2, ts = S.verify_true_autoregressive_decode_mlp(
                        mo, p.read_bytes(), wt_dtype="f2"
                    )
                    passed = (
                        np.array_equal(q2, data["q"])
                        and s2.tobytes() == data["scale"].tobytes()
                        and np.array_equal(
                            M.canonical_faces(f2), M.canonical_faces(m.faces)
                        )
                    )
                    return "exact" if passed else "mismatch", ts
                except Exception as e:
                    return "error_" + type(e).__name__, time.perf_counter() - t

        ok, sec = replay(b)
        bulk_ok = ok if a == b else replay(a)[0]
        bets = [r for r in streams if r["asset"] == name]
        best = min(bets, key=lambda r: int(r["total_B"]))
        bestB = int(best["total_B"])
        pathB = int(
            next(r["total_B"] for r in bets if r["tag"] == "pathB_raw_planes_zstd")
        )
        rows.append(
            dict(
                asset=name,
                split=m.split,
                seed=17,
                weight_B=len(weights),
                repo_per_asset_B=row["total_disk_B"],
                cpu_batch_B=len(a),
                cpu_batch3_B=len(b),
                changed_cdf_rows=diffs,
                bitstream_changed=(a != b),
                bulk_replay=bulk_ok,
                batch3_replay=ok,
                cpu_train_s=round(train_s, 3),
                cpu_batch3_replay_s=round(sec, 3),
                path_b_B=pathB,
                best_stream_tag=best["tag"],
                best_stream_B=bestB,
                saved_vs_best_B=bestB - len(b),
                saved_vs_best_pct=round(100 * (1 - len(b) / bestB), 4),
                cpu_batch3_sha256=hashlib.sha256(b).hexdigest(),
            )
        )
        dump("rans_replay", rows)
        print(rows[-1], flush=True)
        gc.collect()


if __name__ == "__main__":
    main()
