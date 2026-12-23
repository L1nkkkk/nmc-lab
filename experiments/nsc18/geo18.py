"""Paid cage reconstruction. Fit in rest space and repair on training poses only."""

from stencils18 import *
from uv18 import uv_fit, det
from cage_motion18 import moving


def new_scene(src, mo, cap, alt):
    high, low, ids, rows = shape(src, mo, alt, cap)
    require(sum(x["lost"] for x in rows) == 0 and count(low) <= int(count(src) * cap), "wrong topology")
    low = A.raw_base(src, mo, C.freeze(M.encode_base(low, mo, 1)))
    return high, low, ids


def unpack(path, mo):
    meta, raw = C.unpack(path)
    require(meta["format"] == "NSC18b", "wrong file format")
    parts = [M.build(p, p.pos) for p in M.decode_base(raw["base"], mo)]
    base = C.restore_scene(meta, parts, raw["rig"], {})
    typ = meta["operator"]
    flags = raw.get("flags", {})
    children = []
    for i, p in enumerate(parts):
        if typ == "flat":
            q = M.refine(p, 1)[0]
            q = M.build(q, q.pos)
        else:
            op = Op(p, flags[f"p{i}"], typ, stored=flags[f"f{i}"])
            q = op.output(op.V)
        children.append(q)
    return base, S.regroup(base, children), flags


def ops_for(sc, kind, flags):
    return [Op(p, flags[f"p{i}"], kind, stored=flags[f"f{i}"]) for i, p in enumerate(M.parts(sc))]


def linear(sc):
    ps = []
    for p in M.parts(sc):
        q = M.refine(p, 1)[0]
        ps.append(M.build(q, q.pos))
    return S.regroup(sc, ps)


def pack(path, sc, mo, kind, flags, meta, rig):
    streams = dict(base=C.freeze(M.encode_base(sc, mo, 1.0)), rig=rig)
    if kind != "flat":
        streams["flags"] = C.freeze(flags)
    return C.pack(path, dict(meta, format="NSC18b", operator=kind), streams)


def array_offsets(sc):
    ids = {(p.mesh_id, p.prim_id): i for i, p in enumerate(M.parts(sc))}
    return [ids[p.mesh_id, p.prim_id] for inst in sc.instances for p in sc.primitives[inst.mesh_id]]


def protect(ops, cage, flat, decoded, flags, frames):
    # Only alter unsafe stencils and their contributing control vertices.
    bad = None
    f = pose(flat, 0.0)[1]
    for t in frames:
        x, y = moving(flat, [flat, decoded], t)
        n = E.area_vector((x, f))
        g = E.area_vector((y, f))
        mark = (g * n).sum(1) < 0.20 * (n * n).sum(1)
        bad = mark if bad is None else bad | mark
    changed = 0
    start = 0
    ps = M.parts(cage)
    for i in array_offsets(flat):
        op = ops[i]
        end = start + len(op.child.faces)
        risky = np.unique(op.child.faces[bad[start:end]])
        start = end
        if not len(risky):
            continue
        ids = op.reindex[risky]
        nv = len(op.V)
        touched = np.unique(np.r_[ids[ids < nv], op.e[ids[ids >= nv] - nv].ravel()])
        fixed = op.fixed.copy()
        fixed[touched] = True
        smooth = op.smooth & ~fixed[op.e].any(1)
        flags[f"f{i}"] = np.packbits(np.r_[smooth, fixed])
        op.fixed = fixed
        op.smooth = smooth
        mask = fixed[op.key]
        v = ps[i].pos.copy()
        changed += int((v[mask] != op.V[op.key[mask]]).any(1).sum())
        v[mask] = op.V[op.key[mask]]
        ps[i] = M.build(ps[i], v)
    return S.regroup(cage, ps), int(bad.sum()), changed


def build(a, src, mo, path, cap, tag, previous=None):
    start = time.perf_counter()
    alt = tag.startswith("alt")
    kind = "loop" if "loop" in tag else "pn" if "pn" in tag else "flat"
    high, low, ids = new_scene(src, mo, cap, alt)
    meta, rig = S.metadata(low)
    trace = []
    grad = []
    flags = {}
    out = path / "shape.n18"
    if tag.endswith("_uv"):
        b, p, flags = unpack(previous / "shape.n18", mo)
        if a.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        moved, grad = uv_fit(src, high, b, p, ids, a.steps, a.device)
        dump(path / "uv.csv", grad)
        # Copy the Q16 words for positions, skin and other UVs exactly.
        _, raw = C.unpack(previous / "shape.n18")
        base = raw["base"]
        for i, (old, new) in enumerate(zip(M.parts(b), M.parts(moved))):
            _, _, _, nv, nf, skin = map(int, base[f"desc{i}"])
            lo, span = base[f"box{i}"]
            arr = (
                mo.decode_vertices(base[f"v{i}"].tobytes(), nv, (len(lo) + 1 + 8 * skin) * 2)
                .view("<u2")
                .copy()
            )
            uv = np.clip((new.uv0 - lo[3:5]) / np.maximum(span[3:5], 1e-20), 0.0, 1.0)
            arr[:, 3:5] = np.rint(uv * 65535).astype("<u2")
            base[f"v{i}"] = np.frombuffer(mo.encode_vertices(arr), np.uint8)
        sizes = C.pack(
            out,
            dict(meta, format="NSC18b", operator=kind),
            dict(base=C.freeze(base), rig=rig, flags=C.freeze(flags)),
        )
        b2, r2, _ = unpack(out, mo)
        for x, y in zip(M.parts(p), M.parts(r2)):
            for k in ("pos", "joints", "weights", "faces"):
                require(np.array_equal(getattr(x, k), getattr(y, k)), "UV-only geometry changed")
        for x, y in zip(M.parts(b), M.parts(b2)):
            u = det(x.uv0, x.faces)
            v = det(y.uv0, y.faces)
            require(not ((np.abs(u) > 1e-14) & (u * v <= 0)).any(), "UV fold after Q16")
    else:
        ops = []
        ps = []
        for i, (h, p, ix) in enumerate(zip(M.parts(high), M.parts(low), ids)):
            pairs, lock = prepare(h, p, ix)
            op = Op(p, pairs, kind, lock)
            cur = op.V if tag.endswith("0") else fit(op, Target(h))
            ps.append(M.build(p, cur[op.key].astype("f4")))
            flags[f"p{i}"] = pairs
            flags[f"f{i}"] = op.flags
            ops.append(op)
        sc = S.regroup(low, ps)
        flat = linear(low)
        for iteration in range(9):
            sizes = pack(out, sc, mo, kind, flags, meta, rig)
            if "safe" not in tag:
                break
            _, cand, _ = unpack(out, mo)
            if iteration == 8:
                break
            sc, bad, frozen = protect(ops, sc, flat, cand, flags, (0.0, 0.31, 0.50, 0.735, 1.0))
            trace.append(dict(iteration=iteration, risk=bad, reset=frozen))
            if not bad:
                break
        if trace:
            dump(path / "guard.csv", trace)
    b, decoded, marks = unpack(out, mo)
    require(count(decoded) == 4 * count(b), "child face count")
    note = dict(
        asset=src.name,
        tag=tag,
        cap=cap,
        base_F=count(b),
        draw_F=count(decoded),
        base_B=sizes["base"],
        flags_B=sizes.get("flags", 0),
        rig_B=sizes["rig"],
        mesh_B=out.stat().st_size,
        guard_rounds=len(trace),
        uv_steps=a.steps if grad else 0,
        peak_uv_B=int(torch.cuda.max_memory_allocated()) if grad and a.device == "cuda" else 0,
        encode_verify_s=time.perf_counter() - start,
        sha=sha(out),
    )
    save(path / "model.json", note)
    return note


def decode_geo(path, mo):
    if path.suffix == ".n17":
        return A.decode(path, mo)[0]
    return unpack(path, mo)[1]


def geometry(src, rec, poses, samples, seed=719):
    rows = []
    for t in poses:
        x, y = pose(src, t), pose(rec, t)
        diag = np.linalg.norm(np.ptp(x[0], axis=0))
        f = E.directional(x, y, samples, diag, seed)
        r = E.directional(y, x, samples, diag, seed)
        rows.append(
            dict(
                t=t,
                n=samples,
                p99=max(f["p99_ppm"], r["p99_ppm"]),
                angle=max(f["angle_mean"], r["angle_mean"]),
                **{k + s: v for k, z in [("fwd_", f), ("rev_", r)] for s, v in z.items()},
            )
        )
    return rows


def motion(ref, child, ops, base):
    # Two orientation references and a separate skin-then-subdivide control.
    scenes = [ref, child]
    f = pose(ref, 0.0)[1]

    rows = []
    order = array_offsets(base)
    ids = []
    reps = []
    offset = 0
    for i in order:
        op = ops[i]
        _, first, inv = np.unique(op.reindex, return_inverse=True, return_index=True)
        a = np.flatnonzero(first[inv] != np.arange(len(inv)))
        ids.extend(offset + a)
        reps.extend(offset + first[inv[a]])
        offset += len(inv)
    ids = np.asarray(ids, "i8")
    reps = np.asarray(reps, "i8")
    for p, q in zip(M.parts(ref), M.parts(child)):
        for field in ("faces", "joints", "weights"):
            require(np.array_equal(getattr(p, field), getattr(q, field)), "motion correspondence")
    for j in range(41):
        t = j / 40
        x, y = moving(ref, scenes, t)
        if j in (0, 20, 40):
            require(np.array_equal(pose(child, t)[0], y), "pose mismatch")
        g = E.area_vector((x, f))
        coarse = np.repeat(E.area_vector((x, f.reshape(-1, 4, 3)[:, [0, 1, 2], [0, 1, 2]])), 4, axis=0)
        v = moving(base, [base], t)[0]
        temp = []
        start = 0
        for i in order:
            op = ops[i]
            u = v[start : start + len(op.key)]
            start += len(u)
            temp.append(op.points(u[op.first])[op.reindex].astype("f4"))
        z = np.vstack(temp).astype("f8")
        diag = np.linalg.norm(np.ptp(x, axis=0))
        for label, pos in [("refine_first", y), ("skin_first", z)]:
            a = E.area_vector((pos, f))
            gap = np.linalg.norm(pos[ids] - pos[reps], axis=1)
            rows.append(
                dict(
                    pose=t,
                    order=label,
                    vs_parent=int(((a * coarse).sum(1) < 0).sum()),
                    vs_flat=int(((a * g).sum(1) < 0).sum()),
                    degenerate=int((np.linalg.norm(a, axis=1) <= diag**2 * 1e-14).sum()),
                    pairs=len(ids),
                    separated=int((gap > 0).sum()),
                    gap_ppm=1e6 * gap.max(initial=0.0) / diag,
                )
            )
    return rows


def evaluate_mesh(src, mo, file, folder, a, cap=None, tag=None):
    t = time.perf_counter()
    rec = decode_geo(file, mo)
    elapsed = time.perf_counter() - t
    rows = geometry(src, rec, a.eval_times, a.samples)
    dump(folder / "surface.csv", rows)
    out = dict(
        draw_F=count(rec),
        p99=max(z["p99"] for z in rows),
        angle=max(z["angle"] for z in rows),
        mesh_B=file.stat().st_size,
        mesh_sha=sha(file),
        cpu_readback_s=elapsed,
    )
    if cap is not None:
        high, low, ids = new_scene(src, mo, cap, tag.startswith("alt"))
        base, rec, flags = unpack(file, mo)
        if not flags:
            for i, (h, p, ix) in enumerate(zip(M.parts(high), M.parts(low), ids)):
                pairs, lock = prepare(h, p, ix)
                flags[f"p{i}"] = pairs
                flags[f"f{i}"] = Op(p, pairs, "flat", lock).flags
        kind = "loop" if "loop" in tag else "pn" if "pn" in tag else "flat"
        hist = motion(linear(low), rec, ops_for(base, kind, flags), base)
        dump(folder / "motion.csv", hist)
        for o in ("refine_first", "skin_first"):
            for k in ("vs_parent", "vs_flat", "degenerate", "separated"):
                out[o + "_" + k] = sum(r[k] for r in hist if r["order"] == o)
        if tag in ("loop_safe", "alt_loop_safe", "pn_safe", "alt_pn_safe"):
            # Candidate choice uses only training times. Report both candidates regardless.
            train = geometry(src, rec, (0.31, 0.735), 16000, 1802)
            dump(folder / "search.csv", train)
            out["train_score"] = max(z["p99"] + 50 * z["angle"] for z in train)
    return out
