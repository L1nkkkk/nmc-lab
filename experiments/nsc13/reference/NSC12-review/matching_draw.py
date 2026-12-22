"""Optional local benchmark. Time fresh in-memory input through a completed 512x512 draw.
Requires the NSC 12 Python environment, assets, ModernGL, and the matching meshoptimizer library.
With --smoke: skip all timing and allow a software implementation for correctness checks.
"""

import argparse, csv, random, sys, time
from pathlib import Path
import numpy as np
import moderngl as gl

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("repo", type=Path)
parser.add_argument("--lib", type=Path)
parser.add_argument("--smoke", action="store_true")
parser.add_argument(
    "--assets", nargs="+", default=["rock", "DragonAttenuation", "ABeautifulGame"]
)
parser.add_argument("--reps", type=int, default=31)
parser.add_argument("--out", type=Path, default=Path("draw-results"))
args = parser.parse_args()
sys.path.insert(0, str(args.repo.resolve() / "experiments/nsc12"))
import assets_nsc12 as A
import container as N
import mesh_ops as M
import nsc12_codecs as C
import gpu_nsc12 as G


def run(ctx, mo, m, rows):
    q, scale = M.quantize_q16(m.pos)
    n = len(q)
    cpu_blob = C.encode_ns12_stream(
        mo, m.pos, m.faces, C.CODEC_MESHOPT_V1, "raw", N.OUTER_NONE
    )
    gpu_blob = C.encode_ns12_stream(
        mo, m.pos, m.faces, C.CODEC_LOCAL_AABB_RAW, "raw", N.OUTER_NONE, page_size=64
    )
    h, s = N.parse_ns12(cpu_blob)
    f, _ = N.decode_index_section(mo, s[N.SEC_INDEX])
    if not np.array_equal(M.canonical_faces(f), M.canonical_faces(m.faces)):
        raise RuntimeError("Index mismatch before test")

    def v4(x):
        a = np.ones((n, 4), dtype="<f4")
        a[:, :3] = x
        return a

    ref = v4(M.dequantize_q16(q, scale))
    fp_blob = ref.tobytes()
    idx_blob = f.tobytes()
    src = G.COMP_LOCAL_AABB_SHADER.replace("{wg}", "256")
    check_comp = ctx.compute_shader(src)
    timing_src = src.replace("outQ16[gid] = uvec4(qx, qy, qz, 0u);", "")
    timing_src = timing_src.replace(
        "layout(std430, binding = 3) writeonly buffer OutQ16 { uvec4 outQ16[]; };", ""
    )
    assert "outQ16" not in timing_src
    comp = ctx.compute_shader(timing_src)
    draw = ctx.program(vertex_shader=G.DRAW_VERT, fragment_shader=G.DRAW_FRAG)
    qdraw = ctx.program(
        vertex_shader="""#version 430 core
in uvec4 in_q;
uniform vec3 u_low, u_step;
uniform mat4 u_mvp;
void main() { gl_Position = u_mvp * vec4(u_low + vec3(in_q.xyz)*u_step,1.); }""",
        fragment_shader=G.DRAW_FRAG,
    )
    for prog in (draw, qdraw):
        prog["u_mvp"].write(G._ortho_mvp(m.pos).tobytes())
    fb = ctx.simple_framebuffer((512, 512))
    fb.use()
    lanes = [
        "preexpanded_float32",
        "mo_to_float32",
        "mo_to_packed_q16",
        "aabb_to_float32",
    ]

    def trial(lane, validate=False):
        # Inputs are immutable CPU bytes. All buffer allocations/uploads including indices occur below.
        ctx.finish()
        t0 = time.perf_counter_ns()
        resources = []
        prog, fmt, attribute = draw, "4f", "in_pos"
        if lane == "preexpanded_float32":
            idx = idx_blob
            verts = fp_blob
            size = len(verts) + len(idx)
        elif lane.startswith("mo_"):
            h, segs = N.parse_ns12(cpu_blob)
            ix, _ = N.decode_index_section(mo, segs[N.SEC_INDEX])
            u = mo.decode_vertices(segs[N.SEC_POS][8:], h["n_verts"], 8).view("<u2")
            if validate and not (
                np.array_equal(u[:, :3], q)
                and np.array_equal(ix, f)
                and h["scale"].tobytes() == scale.tobytes()
            ):
                raise RuntimeError("meshopt output mismatch")
            idx = ix.tobytes()
            size = len(cpu_blob)
            if lane == "mo_to_packed_q16":
                prog, fmt, attribute = qdraw, "4u2", "in_q"
                prog["u_low"].value = tuple(h["scale"][:3].tolist())
                prog["u_step"].value = tuple(h["scale"][3:].tolist())
                verts = u.tobytes()
            else:
                verts = v4(M.dequantize_q16(u[:, :3], h["scale"])).tobytes()
        else:
            p = G.prepare_gpu_local_aabb_buffers(gpu_blob, mo)
            if validate and not np.array_equal(p["faces"], f):
                raise RuntimeError("AABB index mismatch")
            idx = p["faces"].tobytes()
            size = len(gpu_blob)
        t1 = time.perf_counter_ns()
        ib = ctx.buffer(idx)
        if lane == "aabb_to_float32":
            shader = check_comp if validate else comp
            d = ctx.buffer(p["page_dir"].tobytes())
            w = ctx.buffer(p["words"].tobytes())
            vb = ctx.buffer(reserve=n * 16)
            resources.extend((d, w))
            for k, b in enumerate((d, w, vb)):
                b.bind_to_storage_buffer(k)
            if validate:
                qb = ctx.buffer(reserve=n * 16)
                qb.bind_to_storage_buffer(3)
                resources.append(qb)
            shader["u_low"].value = tuple(p["scale"][:3].tolist())
            shader["u_step"].value = tuple(p["scale"][3:].tolist())
            shader["u_num_pages"].value = p["n_pages"]
            shader.run(p["n_pages"])
            ctx.memory_barrier()
        else:
            vb = ctx.buffer(verts)
        vao = ctx.vertex_array(prog, [(vb, fmt, attribute)], index_buffer=ib)
        fb.clear(0.0, 0.0, 0.0, 1.0)
        vao.render(gl.TRIANGLES)
        ctx.finish()
        t2 = time.perf_counter_ns()
        if validate:
            if lane == "aabb_to_float32" and not np.array_equal(
                np.frombuffer(qb.read(), "<u4").reshape(-1, 4)[:, :3], q
            ):
                raise RuntimeError("GPU Q16 mismatch")
            if lane != "mo_to_packed_q16":
                np.testing.assert_allclose(
                    np.frombuffer(vb.read(), "<f4").reshape(-1, 4),
                    ref,
                    rtol=0,
                    atol=max(np.ptp(m.pos, axis=0).max(), abs(m.pos).max(), 1.0e-8)
                    * 3e-7,
                )
            assert ib.read() == idx_blob
            if not np.any(np.frombuffer(fb.read(components=3), "u1")):
                raise RuntimeError("Empty framebuffer")
        for b in [vao, vb, ib, *resources]:
            b.release()
        return size, (t1 - t0) / 1e6, (t2 - t0) / 1e6

    for lane in lanes:
        trial(lane, True)
        trial(lane)
    print(m.name, "validated", len(lanes), "paths", flush=True)
    if not args.smoke:
        rng = random.Random(17)
        for i in range(args.reps):
            rng.shuffle(lanes)
            for lane in lanes:
                size, prep, wall = trial(lane)
                rows.append(
                    dict(
                        asset=m.name,
                        lane=lane,
                        rep=i,
                        input_B=size,
                        index_upload_B=len(idx_blob),
                        cpu_prepare_ms=round(prep, 6),
                        memory_to_draw_ms=round(wall, 6),
                        gpu=ctx.info["GL_RENDERER"],
                        gl_version=ctx.info["GL_VERSION"],
                    )
                )
    for b in (fb, draw, qdraw, comp, check_comp):
        b.release()


def main():
    if not args.smoke and args.reps < 2:
        parser.error("Use multiple trials for percentile reporting")
    ctx = gl.create_standalone_context(
        require=430, **({"backend": "egl"} if sys.platform.startswith("linux") else {})
    )
    if not args.smoke:
        G.verify_gl_context(ctx)
    print(ctx.info["GL_RENDERER"], "smoke only" if args.smoke else "timing", flush=True)
    mo = M.MeshOpt(args.lib)
    if not args.smoke:
        args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for name in args.assets:
        run(ctx, mo, A.load_asset(name, offline=True), rows)
        if not args.smoke:
            with (args.out / "draw.csv").open("w", encoding="utf8", newline="") as f:
                out = csv.DictWriter(f, list(rows[0]))
                out.writeheader()
                out.writerows(rows)
            for lane in sorted({r["lane"] for r in rows}):
                vals = [
                    r["memory_to_draw_ms"]
                    for r in rows
                    if r["asset"] == name and r["lane"] == lane
                ]
                print(
                    name,
                    lane,
                    "memory to draw ms p50/p95",
                    np.percentile(vals, [50, 95]).round(4),
                )
    ctx.release()


if __name__ == "__main__":
    main()
