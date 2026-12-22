"""Fixed list of additional glTF assets. Use HTTPS to download them into the NSC12 cache."""

from recheck import A, dump
from concurrent.futures import ThreadPoolExecutor
import json, struct, hashlib, urllib.request

NAMES = [
    "Duck",
    "BarramundiFish",
    "CesiumMilkTruck",
    "ToyCar",
    "SciFiHelmet",
    "BrainStem",
    "RiggedFigure",
    "MosquitoInAmber",
]


def fetch(name):
    row = dict(
        asset=name,
        sha256="",
        file_B=0,
        vertices=0,
        faces=0,
        primitives=0,
        instances=0,
        skin="",
        status="",
    )
    try:
        if name == "SciFiHelmet":
            for ext in ["gltf", "bin"]:
                p = A.CACHE_NSC12 / f"{name}.{ext}"
                p.parent.mkdir(exist_ok=True, parents=True)
                if not p.exists():
                    url = f"https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/{name}/glTF/{name}.{ext}"
                    with urllib.request.urlopen(url, timeout=60) as r:
                        p.write_bytes(r.read())
            doc = json.loads((A.CACHE_NSC12 / f"{name}.gltf").read_bytes())
            assert doc["buffers"] == [{"uri": "SciFiHelmet.bin", "byteLength": 3643848}]
        else:
            path = A.fetch_khronos_glb(name, offline=False)
            r = path.read_bytes()
            doc = json.loads(r[20 : 20 + struct.unpack_from("<I", r, 12)[0]])
        assert "KHR_draco_mesh_compression" not in doc.get("extensionsRequired", [])
        assert all(
            p.get("mode", 4) == 4 for m in doc["meshes"] for p in m["primitives"]
        )
        assert not any("sparse" in a for a in doc.get("accessors", []))
        m = load(name)
        row.update(
            sha256=m.file_sha256,
            file_B=m.file_bytes,
            vertices=len(m.pos),
            faces=len(m.faces),
            primitives=m.primitive_count,
            instances=m.node_instances,
            skin=m.has_skin,
            status="ok",
        )
    except Exception as e:
        row["status"] = type(e).__name__ + " " + str(e)
    print(row, flush=True)
    return row


def load(name):
    path = (
        (A.CACHE_NSC12 / "SciFiHelmet.gltf")
        if name == "SciFiHelmet"
        else A.fetch_khronos_glb(name, offline=True)
    )
    m = A.load_gltf_or_glb(
        name,
        path,
        dict(split="additional", family="other", source="Khronos glTF-Sample-Assets"),
    )
    if name == "SciFiHelmet":
        m.file_sha256 = hashlib.sha256(
            path.read_bytes() + path.with_suffix(".bin").read_bytes()
        ).hexdigest()
    return m


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(fetch, NAMES))
    dump("fresh_inputs", rows)
