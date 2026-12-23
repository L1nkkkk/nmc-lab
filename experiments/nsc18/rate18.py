"""P2/P3 pilot. Equal decoded sparse targets, actual charged prediction side information."""

from geo18 import *


def features(base, mesh, flags, kind):
    # Positions/normals on the decoded mesh only. ID order and wedge groups are implicit.
    point = []
    feat = []
    fan = []
    parts = M.parts(mesh)
    ops = ops_for(base, kind, flags)
    offset = 0
    for op, p in zip(ops, parts):
        uniq, first, inv = np.unique(op.reindex, return_index=True, return_inverse=True)
        x = p.pos[first].astype("f8")
        f = inv[p.faces]
        n = M.normals(x, f)
        edges = np.unique(np.sort(np.stack((f, np.roll(f, -1, 1)), 2).reshape(-1, 2), axis=1), axis=0)
        i, j = edges.ravel(), edges[:, ::-1].ravel()
        edge_len = np.linalg.norm(x[i] - x[j], axis=1)
        size = np.linalg.norm(np.ptp(x, axis=0)) + 1e-12
        lap = np.zeros_like(x)
        np.add.at(lap, i, x[j] - x[i])
        lap /= np.maximum(1e-12, np.bincount(i, weights=edge_len, minlength=len(x)))[:, None]
        feat.append(np.c_[(x - x.mean(0)) / size, n, lap, (uniq < len(op.V)).astype(float)])
        point.append(x)
        fan.append(inv + offset)
        offset += len(x)
    return np.vstack(point), np.rint(np.vstack(feat) * 1024).clip(-4096, 4096).astype("i4"), fan


def torch_model(x, y, device, steps, seed):
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 32), torch.nn.ReLU(), torch.nn.Linear(32, 3)).to(
        device
    )
    inp = torch.as_tensor(x, dtype=torch.float32, device=device) / 1024
    target = torch.as_tensor(y, dtype=torch.float32, device=device) / 128
    optim = torch.optim.Adam(net.parameters(), lr=0.01)
    training = []
    t0 = time.perf_counter()
    for step in range(steps):
        idx = torch.randint(len(inp), (min(16384, len(inp)),), device=device)
        pred = net(inp[idx])
        loss = (pred - target[idx]).abs().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if step == 0 or (step + 1) % 64 == 0 or step + 1 == steps:
            training.append(dict(step=step + 1, loss=float(loss.detach())))
    weights = {
        str(i): np.rint(p.detach().cpu().numpy().astype("f8") * 4096).clip(-32767, 32767).astype("<i2")
        for i, p in enumerate(net.parameters())
    }
    return (
        weights,
        training,
        time.perf_counter() - t0,
        torch.cuda.max_memory_allocated() if device == "cuda" else 0,
    )


def predict(x, w):
    # Q10 input, Q12 parameters. Only integer operations when replaying the predictor.
    h = np.maximum(0, x.astype("i8") @ w["0"].T + w["1"].astype("i8") * 1024)
    return (
        ((h @ w["2"].T + w["3"].astype("i8") * (1 << 22) + (1 << 26)) >> 27)
        .clip(-32767, 32767)
        .astype("i4")
    )


def read_delta(file, feat, expected):
    meta, r = C.unpack(file)
    require(meta["base"] == expected, "wrong parent")
    ids = np.cumsum(r["sparse"]["gaps"], dtype="i8")
    v = r["sparse"]["res"].astype("i4")
    require(len(ids) == len(v) and np.all(np.diff(ids) > 0), "bad support")
    if meta["codec"] == "prev":
        v = np.cumsum(v, axis=0, dtype="i4")
    if meta["codec"] == "mlp":
        v += predict(feat[ids], r["network"])
    return ids, v, meta["unit"]


def probe(a, src, mo, root, path, tag, cap):
    kind = "loop" if "loop" in tag else "pn"
    base, mesh, flags = unpack(path, mo)
    high, _, _ = new_scene(src, mo, cap, tag.startswith("alt"))
    x, feat, fan = features(base, mesh, flags, kind)
    q = []
    start = 0
    for h, idx in zip(M.parts(high), fan):
        stop = int(idx.max()) + 1
        q.append(Target(h).nearest(x[start:stop]))
        start = stop
    diag = float(np.linalg.norm(np.ptp(x, axis=0)))
    unit = diag * 1e-5
    delta = np.vstack(q) - x
    dist = np.linalg.norm(delta, axis=1) * 1e6 / diag
    quant = np.rint(delta / unit).clip(-32767, 32767).astype("i4")
    parent = sha(path)
    rows = []
    logs = []
    checks = []
    _, f2, _ = features(base, mesh, flags, kind)
    for threshold in a.profile["residual_ppm"]:
        sel = np.flatnonzero(dist >= threshold)
        y = quant[sel]
        if len(sel):
            weights, curve, elapsed, peak = torch_model(
                feat[sel], y, a.device, 4 if a.smoke else a.profile["prediction_steps"], 1801
            )
            logs.extend(dict(threshold=threshold, **r) for r in curve)
        for mode in ["raw", "prev", "mlp"] if len(sel) else ["raw"]:
            begin = time.perf_counter()
            if mode == "mlp":
                r = y - predict(feat[sel], weights)
            elif mode == "prev":
                r = np.diff(y, axis=0, prepend=np.zeros((1, 3), "i4"))
            else:
                r = y
            typ = "<i2" if np.abs(r).max(initial=0) <= 32767 else "<i4"
            streams = {
                "sparse": C.freeze(dict(gaps=np.diff(sel, prepend=0).astype("<u4"), res=r.astype(typ)))
            }
            if mode == "mlp":
                streams["network"] = C.freeze(weights)
            file = root / f"{threshold}-{mode}.n18r"
            sizes = C.pack(file, dict(codec=mode, unit=unit, base=parent, version=1), streams)
            pack_s = time.perf_counter() - begin
            start = time.perf_counter()
            ids, v, scale = read_delta(file, f2, parent)
            decode_s = time.perf_counter() - start
            require(
                np.array_equal(ids, sel) and np.array_equal(v, y) and scale == unit, "residual mismatch"
            )
            rows.append(
                dict(
                    asset=src.name,
                    cap=cap,
                    tag=tag,
                    threshold_rest_ppm=threshold,
                    codec=mode,
                    n=len(x),
                    active=len(ids),
                    support_frac=len(ids) / len(x),
                    base_B=path.stat().st_size,
                    stream_B=file.stat().st_size,
                    network_B=sizes.get("network", 0),
                    combined_B=path.stat().st_size + file.stat().st_size,
                    fit_s=elapsed if mode == "mlp" else 0.0,
                    peak_B=peak if mode == "mlp" else 0,
                    pack_s=pack_s,
                    decode_delta_s=decode_s,
                    target_sha=hashlib.sha256(
                        sel.astype("<i8").tobytes() + v.astype("<i4").tobytes()
                    ).hexdigest(),
                )
            )
        offset = np.zeros_like(x)
        offset[ids] = v * scale
        parts = [M.build(p, (p.pos + offset[ix]).astype("f4")) for p, ix in zip(M.parts(mesh), fan)]
        child = S.regroup(mesh, parts)
        for z in geometry(src, child, a.eval_times, a.samples):
            f = pose(mesh, z["t"])
            g = pose(child, z["t"])
            aa, bb = E.area_vector(f), E.area_vector(g)
            checks.append(
                dict(
                    threshold=threshold,
                    **z,
                    vs_carrier=int(((aa * bb).sum(1) < 0).sum()),
                    degenerate=int(
                        (
                            np.linalg.norm(bb, axis=1) <= np.linalg.norm(np.ptp(g[0], axis=0)) ** 2 * 1e-14
                        ).sum()
                    ),
                )
            )
    if logs:
        dump(root / "training.csv", logs)
    dump(root / "rate.csv", rows)
    dump(root / "corrected.csv", checks)
    return dict(asset=src.name, tag=tag, cap=cap, rows=len(rows), carrier_sha=parent, targets=len(checks))
