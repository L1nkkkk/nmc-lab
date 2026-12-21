from gpu_test import *
import base64

cn = {
    "rock": "岩石",
    "plate": "金属板",
    "Corset": "束身衣",
    "foil": "双层薄片",
    "BoomBox": "音箱",
    "wave": "函数曲面",
    "wall": "砖墙",
    "leather": "皮革",
}


def make(dest, items):
    blob = bytearray()
    cache = {}
    meta = {}

    def store(a):
        b = a.tobytes()
        h = hashlib.sha256(b).hexdigest()
        if h not in cache:
            blob.extend(b"\0" * (-len(blob) % 4))
            cache[h] = [len(blob), len(b)]
            blob.extend(b)
        return cache[h]

    for n in items:
        v, gs, m, e = dataset(n)
        r = {}
        md = dict(
            label=cn[n],
            grid=sheet(n),
            center=(v[:, :3].min(0) + np.ptp(v[:, :3], axis=0) / 2).tolist(),
            scale=float(1.86 / di(v)),
            cases=r,
            size=len(m),
            base=store(v[:, :3].copy()),
            tests=[],
        )
        meta[n] = md

        def add(obj):
            v, f, m, e = obj
            return dict(
                v=store(v),
                f=store(f.astype("u2")),
                m=store(m),
                e=store(e) if e is not None else None,
            )

        r["R"] = dict(lod=[add((v, gs[-1], m, e))] * 3)
        modes = {"T": 2, "D": 1, "DS": 1, "F": 1, "FS": 1, "L": 1, "I": 1}
        if n in ["plate", "rock", "foil", "Corset"]:
            modes.update(A=1, AS=1, B=1, C=1, FX=1, BX=1, AX=1)
        if n in ["plate", "rock"]:
            modes.update(E=1, EQ=1, CX=1)
        if n in ["foil", "Corset", "rock"]:
            modes.update(BP=1, DPX=1)
        if n in ["Corset", "BoomBox"]:
            modes.update(TP4=2, TPR=2)
        if n in ["wave", "wall", "leather"]:
            modes.update(FW=1)
        if dest == "Mobile.html":
            modes = {"T": 2, "D": 1, "F": 1, "B": 1}
        for tag, rate in modes.items():
            name = f"{n}-{tag}-{rate}-17"
            q = dict(np.load("models/" + name + ".npz"))
            j = json.load(open("raw/eval/" + name + ".json"))["stats"]
            keys = "raw gzip db unseen_db p99 n_p95 passed flips new_pairs nonman changed off_delta prefix0 prefix1".split()
            z = dict(
                lod=[add(model(q, i)) for i in range(3)],
                stats={k: j.get(k) for k in keys},
            )
            if "off" in q:
                z["off"] = store(q["off"])
            r[tag] = z
        for mode in ["D", "F"]:
            for (x, y), j in specimens(n, mode, 1):
                md["tests"].append(dict(method=mode, level=j, x=store(x), ref=store(y)))
    text = Path("web/template.html").read_text()
    vert = (
        Path("gpu/surface.vert")
        .read_text()
        .replace("out vec3 nrm;", "out vec3 nrm;out vec3 wp;")
        .replace("vec3 p=position-center;", "wp=position;vec3 p=position-center;")
    )
    frag = (
        Path("gpu/surface.frag")
        .read_text()
        .replace("in vec3 nrm;", "in vec3 nrm;in vec3 wp;")
        .replace("void main()", "uniform int style;\nvoid main()")
        .replace(
            "vec4 a=texture",
            """if(style==1){vec3 p=normalize(cross(dFdx(wp),dFdy(wp)));color=vec4(vec3(.18+.76*abs(dot(p,sun))),1.);return;}
 if(style==2){color=vec4(.38,.93,.85,1.);return;}
 if(style==3){color=vec4(.94,.96,.95,1.);return;}
 vec4 a=texture""",
        )
    )
    payload = json.dumps(
        dict(meta=meta, vs=vert, fs=frag, tf=Path("gpu/infer.vert").read_text()),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    text = (
        text.replace("/*APP*/", Path("web/app.js").read_text())
        .replace("/*DATA*/", payload)
        .replace(
            "/*BASE64*/", base64.b64encode(gzip.compress(blob, 3, mtime=0)).decode()
        )
    )
    Path(dest).write_text(text)


if __name__ == "__main__":
    make("NSC10.html", list(cn))
    make("Mobile.html", ["rock"])
