from eval10 import *
from probes import store, raw


def specimens(n, mode, r):
    b = raw(n, mode, r)
    tag, p, d, _ = parse(b)
    v, _ = anchor(d, p)
    y = infer(tag, d, v, p)
    a = y.shape[1] - 8
    dim = a + 8
    wt = np.concatenate([d["h" + str(i)].ravel() for i in range(4)]).astype("f")
    if mode == "D":
        ids = groups(d, p)
        z = np.zeros_like(y)
        for j, idx in enumerate(ids):
            prev = np.concatenate(ids[:j]) if j else []
            prior = predD(z, prev, idx, v, p, d, True)
            q = []
            for k, u, size in zip(d["depth"], ["geom", "mat"], [a, 8]):
                k = int(k)
                q.append(
                    unbits(d[u + str(j)], k, len(idx) * size).reshape(len(idx), size)
                    - (2 ** (k - 1) - 1)
                )
            e = np.hstack(q) * d["sf" + str(j)]
            if j:
                par, w = neigh(prev, idx, v, p)
                rows = np.c_[par, w, e].astype("f")
                yield package(0, rows, wt, z, d, 0, y[idx]), j
            z[idx] = prior + e
    else:
        k = int(d["stages"][0])
        yield package(1, d["idx0"].reshape(len(y), k // 2), wt, d["book0"], d, k, y), 2


def package(m, rows, wt, p, d, k, ref):
    c = ref.shape[1]
    first = 8 + 2 * c
    hdr = [
        m,
        c,
        len(d["h1"]),
        k,
        len(rows),
        first,
        first + rows.size,
        first + rows.size + wt.size,
    ]
    x = np.concatenate([hdr, d["scale"].ravel(), rows.ravel(), wt, p.ravel()]).astype(
        "f"
    )
    return x, ref.copy()


def shaders():
    kernel = Path("gpu/core.glsl").read_text()
    compute = (
        """#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=64) in;
layout(std430,binding=0) readonly buffer InData{float dataIn[];};
layout(std430,binding=1) writeonly buffer OutData{vec4 dataOut[];};
float R(int i){return dataIn[i];}
"""
        + kernel
        + """
void main(){
 int id=int(gl_GlobalInvocationID.x);
 if(id>=int(R(4)))return;
 vec4 a,b,c; surface(id,a,b,c);dataOut[id*3]=a;dataOut[id*3+1]=b;dataOut[id*3+2]=c;
}
"""
    )
    vertex = (
        """#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D stream;
out vec4 q0;out vec4 q1;out vec4 q2;
float R(int i){return texelFetch(stream,ivec2(i%512,i/512),0).r;}
"""
        + kernel
        + """
void main(){surface(gl_VertexID,q0,q1,q2);gl_Position=vec4(0.,0.,0.,1.);}
"""
    )
    Path("gpu/surface.comp").write_text(compute)
    Path("gpu/infer.vert").write_text(vertex)
    return compute


def run():
    dr = Draw(192)
    ctx = dr.ctx
    print(ctx.info["GL_RENDERER"], ctx.info["GL_VERSION"])
    shader = ctx.compute_shader(shaders())
    print("compiled ES310")
    rows = []
    timings = []
    cp = []

    def measure(stage, fn, i):
        ctx.finish()
        q = ctx.query(time=True)
        t = time.perf_counter_ns()
        with q:
            fn()
        ctx.finish()
        ms = (time.perf_counter_ns() - t) / 1e6
        ns = q.elapsed
        timings.append(
            dict(
                asset=n,
                method=mode,
                rate=r,
                level=j,
                stage=stage,
                rep=i,
                sync_ms=ms,
                query_ms=ns / 1e6 if ns not in [0, 4294967295] else None,
            )
        )

    for n in ["plate", "rock", "wave", "leather", "wall", "Corset", "foil", "BoomBox"]:
        for mode in ["D", "F"]:
            for r in range(3):
                for (x, y), j in specimens(n, mode, r):
                    a = ctx.buffer(x.tobytes())
                    b = ctx.buffer(reserve=48 * len(y))
                    a.bind_to_storage_buffer(0)
                    b.bind_to_storage_buffer(1)

                    def runshader():
                        shader.run((len(y) + 63) // 64)
                        ctx.memory_barrier()

                    measure("first_compute", runshader, 0)
                    pred = np.frombuffer(b.read(), "f").reshape(-1, 12)[:, : y.shape[1]]
                    g = y.shape[1] - 8
                    err = np.abs(pred - y)
                    ns = u8(pred[:, g:]).astype("i") - u8(y[:, g:]).astype("i")
                    rows.append(
                        dict(
                            asset=n,
                            mode=mode,
                            rate=r,
                            level=j,
                            vertices=len(y),
                            channels=y.shape[1],
                            input_B=x.nbytes,
                            write_B=len(y) * 48,
                            xyz_abs_max=err[:, :g].max(),
                            pbr_abs_max=err[:, g:].max(),
                            u8_delta=np.abs(ns).max(),
                            n_diff=np.count_nonzero(ns),
                        )
                    )
                    assert np.isfinite(pred).all() and err.max() < 1e-4
                    if n in ["plate", "rock", "Corset"] and r == 1:
                        for i in range(21):
                            measure("compute", runshader, i)
                    a.release()
                    b.release()
        if n in ["plate", "rock", "Corset"]:
            v, gs, m, e = dataset(n)
            dr.frame(v)
            cam = cams(n)[0]
            for mode in (
                ["T", "I", "A", "B", "C", "D", "E", "F", "L"]
                if n != "Corset"
                else ["T", "D", "F", "L"]
            ):
                r = 1
                j = 2
                b = raw(n, mode)
                z = gzip.compress(b, 6, mtime=0)
                full = decode(b)
                mid = decode(b, level=1)
                for i in range(21):
                    start = time.perf_counter_ns()
                    data = gzip.decompress(z)
                    end = time.perf_counter_ns()
                    decode(data)
                    last = time.perf_counter_ns()
                    cp.append(
                        dict(
                            asset=n,
                            method=mode,
                            rep=i,
                            gunzip_ms=(end - start) / 1e6,
                            cpu_ms=(last - end) / 1e6,
                        )
                    )
                    measure(
                        "upload_draw",
                        lambda: (upload(dr, full), dr.render(cam, False)),
                        i,
                    )
                    measure("cache_draw", lambda: dr.render(cam, False), i)
                    measure(
                        "switch_upload_draw",
                        lambda: (upload(dr, mid), dr.render(cam, False)),
                        i,
                    )
        print(n, rows[-1], flush=True)
    store("compute", rows)
    store("software", timings)
    store("cpu21", cp)


if __name__ == "__main__":
    run()
