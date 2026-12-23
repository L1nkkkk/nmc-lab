"""GPU deployment path. Real BC7 samples and FP16-on-disk Shift XR2 weights."""

from protocol19 import need
import geo18 as G  # noqa: F401
from judge18 import R, V  # noqa: F401
from shift19 import expand, Shift
import torch
import numpy as np

DECODER = """
layout(binding=5) uniform sampler2D chain0;
layout(binding=6) uniform sampler2D chain1;
layout(std430,binding=3) readonly buffer Mat19 { vec4 weights[]; };
uniform float level19;
uniform int dual19;
uniform vec2 native19;

void at19(sampler2D tex,int base, vec2 uv,int j,out vec4 lo,out vec4 hi) {
    // Physical pairs 01 01 21 23 43 45.
    int a=(j/2)*2;
    int b=j<=2 ? 1 : (j<=4 ? 3 : 5);
    vec4 u=(textureLod(tex,uv,float(a))-.5)*(255./256.);
    vec4 v=(textureLod(tex,uv,float(b))-.5)*(255./256.);
    float q[8];
    for(int k=0;k<8;k++){
        int r=base+(8*j+k)*3;
        q[k]=dot(weights[r],u)+dot(weights[r+1],v)+weights[r+2].x;
    }
    lo=vec4(q[0],q[1],q[2],q[3]); hi=vec4(q[4],q[5],q[6],q[7]);
}
void one19(sampler2D tex,int base, vec2 uv,float l,out vec4 lo,out vec4 hi) {
    int j=int(floor(l));
    vec4 a,b,c,d;
    at19(tex,base,uv,j,a,b);
    at19(tex,base,uv,min(j+1,5),c,d);
    lo=clamp(mix(a,c,fract(l)),0.,1.);
    hi=clamp(mix(b,d,fract(l)),0.,1.);
}
void decode19(vec2 uv, float l, out vec4 lo, out vec4 hi) {
    one19(chain0,0,uv,l,lo,hi);
    if(dual19!=0){
        vec4 a,b;
        one19(chain1,144,uv,l,a,b);
        lo=mix(lo,a,level19); hi=mix(hi,b,level19);
    }
}
"""
BRANCH = """
    } else if(u_mode==3) {
        vec2 nativeUV=v_uv*native19;
        float l=clamp(log2(max(1.,max(length(dFdx(nativeUV)),length(dFdy(nativeUV))))),0.,5.);
        vec4 a,b;
        decode19(v_uv,l,a,b);
        base_srgb=a.rgb; ao=a.a;
        nxy=b.xy; rough*=b.z; metal*=b.w;
    } else {
        // Sample quantized BC7"""
TEST = (
    """#version 430
"""
    + DECODER
    + """
layout(local_size_x=1) in;
layout(std430,binding=4) buffer Check19 {vec4 output19[];};
void main(){
    uint i=gl_GlobalInvocationID.x;
    vec4 p=output19[3*i];
    vec4 a,b;
    decode19(p.xy,p.z,a,b);
    output19[3*i+1]=a; output19[3*i+2]=b;
}
"""
)


def renderer(w, h, dev):
    old = R.PR.PBR_FRAG
    tag = "    } else {\n        // Sample quantized BC7"
    need(old.count(tag) == 1, "legacy shader changed")
    new = old.replace(tag, BRANCH).replace("out vec4 fragColor;", DECODER + "\nout vec4 fragColor;")
    new = new.replace("cross(Ngeom, T) * v_tan.w", "cross(Ngeom, T) * (v_tan.w<0.?-1.:1.)")
    R.PR.PBR_FRAG = new
    try:
        r = R.renderer(w, h)
    finally:
        R.PR.PBR_FRAG = old
    gpu = r.ctx.info["GL_RENDERER"]
    if dev == "cuda":
        need("5060 ti" in gpu.lower() and "nvidia" in gpu.lower(), "wrong PBR GPU " + gpu)
    return r


def constants(q, i, g):
    h = {k: torch.from_numpy(v[i : i + 1].astype("f4")) for k, v in q.items() if not k.startswith("g")}
    values = expand(h)[0]
    if "correction" in h:
        values[:, 4:7] += h["correction"][0] * (g - 0.5)
    result = np.zeros((6, 8, 12), "f4")
    result[:, :, :9] = values.numpy()
    return result


class Group:
    def __init__(self, r, data, i, dims, native):
        self.r, self.data, self.i, self.native = r, data, i, native
        self.level = 0.0
        w, h = dims
        self.chains = []
        for q in data:
            chunks = [q[f"g{i}_{j}"].tobytes() for j in range(6)]
            for j, b in enumerate(chunks):
                need(len(b) == 16 * (((w >> j) + 3) // 4) * (((h >> j) + 3) // 4), "wrong GPU BC7 length")
            tex = r.upload_bc_compressed_mip_texture(w, h, chunks, 0x8E8C)
            tex.anisotropy = 1.0
            self.chains.append(tex)
        self.coeff = r.ctx.buffer(reserve=6 * 8 * 12 * 4 * len(data))
        self.set(0.0)

    def set(self, g):
        self.level = g
        self.coeff.write(b"".join(constants(q, self.i, g).tobytes() for q in self.data))

    def bind(self, p):
        self.chains[0].use(5)
        self.chains[-1].use(6)
        self.coeff.bind_to_storage_buffer(3)
        if "native19" in p:
            p["native19"].value = tuple(self.native)
        p["level19"].value = self.level
        p["dual19"].value = int(len(self.chains) == 2)

    def use(self, location):
        self.bind(self.r.prog)

    def release(self):
        self.coeff.release()
        for t in self.chains:
            t.release()


def upload(ren, sc, meta, raw):
    mats = {}
    owned = []
    cache = {}
    groups = {}

    def img(i):
        if i is None:
            return None
        if i not in cache:
            tex = ren.upload_raw_rgba_mip_texture(sc.decode_image_rgba(i))
            sc._img_cache.clear()
            owned.append(tex)
            cache[i] = tex
        return cache[i]

    packs = [raw["material"]] + ([raw["second"]] if "second" in raw else [])
    for m, g in zip(sc.materials, meta["mapping"]):
        if g >= 0:
            if g not in groups:
                groups[g] = Group(ren, packs, g, meta["dims"][g], meta["native"][g])
                owned.append(groups[g])
            cfg = dict(mode=3, t0=groups[g], has_norm=True, has_orm=True)
        else:
            base = img(m.base_img)
            if base is None:
                base = ren.upload_raw_rgba_mip_texture(np.full((4, 4, 4), 255, "u1"))
                owned.append(base)
            orm = img(m.mr_img)
            if orm is not None and m.occ_img != m.mr_img:
                a = sc.decode_image_rgba(m.mr_img).copy()
                a[:, :, 0] = 255 if m.occ_img is None else sc.decode_image_rgba(m.occ_img)[:, :, 0]
                orm = ren.upload_raw_rgba_mip_texture(a)
                owned.append(orm)
            cfg = dict(
                mode=0,
                t0=base,
                t1=img(m.normal_img),
                t2=orm,
                has_norm=m.normal_img is not None,
                has_orm=orm is not None,
            )
        mats[m.slot_id] = dict(cfg, tex_em=img(m.emissive_img), tex_cc=img(m.clearcoat_img))
    need(ren.ctx.error == "GL_NO_ERROR", "GL upload error")
    return mats, owned, groups


@torch.no_grad()
def parity(r, groups, meta, raw):
    # Compare to packed head and a separate CPU BC7 decoder. Small differences are
    # expected from hardware interpolation precision and are reported, not rounded away.
    cs = r.ctx.compute_shader(TEST)
    nets = [Shift.restore(meta["dims"], raw[k]) for k in ("material", "second") if k in raw]
    data = np.zeros((128, 3, 4), "f4")
    rng = np.random.default_rng(1933)
    data[:, 0, :2] = rng.uniform(-0.2, 1.2, (len(data), 2))
    data[:, 0, 2] = np.linspace(0, 5, len(data))
    buf = r.ctx.buffer(data.tobytes())
    buf.bind_to_storage_buffer(4)
    results = []
    uv = torch.tensor(data[:, 0, :2])
    l = torch.tensor(data[:, 0, 2])
    for i, g in groups.items():
        for level in (0.0, 0.5, 1.0):
            g.set(level)
            g.bind(cs)
            cs.run(len(data), 1, 1)
            r.ctx.memory_barrier()
            hw = np.frombuffer(buf.read(), "f4").reshape(data.shape)[:, 1:].reshape(len(data), 8)
            y = [n(torch.full((len(l),), i), uv, l, torch.full_like(l, level)).numpy() for n in nets]
            err = np.abs(hw - (y[0] * (1 - level) + y[-1] * level))
            results.append(
                dict(group=i, level=level, n=len(l), mae=float(err.mean()), max_abs=float(err.max()))
            )
            need(
                np.isfinite(err).all() and err.mean() < 0.012 and err.max() < 0.25,
                "shader mismatch " + str(results[-1]),
            )
    buf.release()
    cs.release()
    need(r.ctx.error == "GL_NO_ERROR", "GL shader parity")
    return results
