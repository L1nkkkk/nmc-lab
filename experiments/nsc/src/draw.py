from common import *
import moderngl as gl, point_cloud_utils as pc
from math import sin, cos, radians


def desktop(name):
    return (
        Path("gpu/surface." + name)
        .read_text()
        .replace("#version 300 es", "#version 430")
        .replace("precision highp float;", "")
    )


def view(n, yaw, pitch, sun, scale=1.0):
    a, b = map(radians, [yaw + (0 if sheet(n) else 180), pitch])
    eye = np.array([sin(a) * cos(b), sin(b), cos(a) * cos(b)])
    x = np.array([cos(a), 0, -sin(a)])
    y = np.cross(eye, x)
    L = norm(eye * sun[2] + x * sun[0] + y * sun[1])
    return eye, x, y, L, scale


def cams(n):
    if sheet(n):
        angles = [(0, 12), (-34, -18), (67, 7)]
    else:
        angles = [(15, 9), (-49, -13), (138, 16)]
    return [
        view(n, x, y, L)
        for x, y in angles
        for L in [(-0.65, 0.7, 0.65), (0.65, 0.15, 0.95)]
    ]


class Draw:
    def __init__(self, S=384):
        self.size = S
        self.ctx = c = gl.create_standalone_context(backend="egl", require=430)
        self.fb = c.simple_framebuffer((S, S), components=4)
        self.fb.use()
        c.enable(gl.DEPTH_TEST)
        self.pr = p = c.program(
            vertex_shader=desktop("vert"), fragment_shader=desktop("frag")
        )
        for i, key in enumerate(["albedoAO", "detail", "glow"]):
            p[key].value = i
        self.objects = []

    def clean(self):
        for item in self.objects:
            item.release()
        self.objects = []

    def frame(self, v):
        ext = np.ptp(v[:, :3], axis=0)
        self.center = v[:, :3].min(0) + ext / 2
        self.zoom = 1.86 / np.linalg.norm(ext)

    def setdata(self, data):
        self.clean()
        v, f, m, e = data
        c = self.ctx
        a = c.buffer(v.tobytes())
        b = c.buffer(f.tobytes())
        self.va = c.vertex_array(
            self.pr,
            [
                (
                    a,
                    "3f 3f 4f 2f 3f",
                    "position",
                    "normal",
                    "tangent",
                    "texcoord",
                    "vcolor",
                )
            ],
            b,
            index_element_size=4,
        )
        self.objects = [self.va, a, b]
        for i, chain in enumerate(
            [
                [a[..., :4] for a in m],
                [a[..., 4:] for a in m],
                e if e else [np.zeros((1, 1, 4), "u1")],
            ]
        ):
            w = len(chain[0])
            tex = c.texture((w, w), 4, chain[0].tobytes())
            if len(chain) > 1:
                tex.build_mipmaps()
                for l, x in enumerate(chain[1:], 1):
                    tex.write(x.tobytes(), level=l)
                tex.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
            tex.repeat_x = tex.repeat_y = False
            tex.use(i)
            self.objects.append(tex)
        self.pr["withGlow"].value = int(bool(e))

    def render(self, cam, read=True):
        eye, x, y, L, z = cam
        p = self.pr
        for k, a in zip(
            ["eye", "rightAxis", "upAxis", "sun", "center"], [eye, x, y, L, self.center]
        ):
            p[k].value = tuple(a)
        p["magnify"].value = float(z * self.zoom)
        self.fb.clear(0.043, 0.059, 0.082, 0.0, depth=1.0)
        self.va.render()
        if read:
            return (
                np.frombuffer(self.fb.read(components=4, alignment=1), "u1")
                .reshape(self.size, self.size, 4)[::-1]
                .copy()
            )


def metrics(a, b):
    mask = (a[..., 3] > 0) | (b[..., 3] > 0)
    iou = np.mean((a[..., 3][mask] > 0) & (b[..., 3][mask] > 0))
    e = (a[..., :3].astype("f") - b[..., :3]) / 255
    err = (e**2).mean(2)
    l = int(len(a) // 16)

    def windows(x):
        return x.reshape(l, 16, l, 16).sum((1, 3))

    pop = windows(mask)
    valid = pop >= 64
    local = windows(err * mask)[valid] / pop[valid]
    return dict(
        db=ps(e[mask]),
        iou=iou,
        coverage=mask.mean(),
        p99_abs=float(np.percentile(np.abs(e[mask]), 99)),
        worst_tile=-10 * np.log10(max(1.0e-12, local.max())),
    )


def normals(p, f):
    t = p[f, ..., :3].astype("d")
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(n, axis=1)
    return norm(n), area


def edges(v, f):
    p, ids = np.unique(v[:, :3], axis=0, return_inverse=True)
    t = ids.ravel()[f]
    a, c = np.unique(
        np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1),
        axis=0,
        return_counts=True,
    )
    return int((c == 1).sum()), int((c > 2).sum())


def distances(p, f, v, g):
    def dist(p, f, v, g):
        rng = np.random.default_rng(913)
        n, a = normals(p, f)
        j = rng.choice(len(f), 8192, p=a / a.sum())
        samples = (p[f[j]] * rng.dirichlet(np.ones(3), len(j))[:, :, None]).sum(1)
        d, i, _ = pc.closest_points_on_mesh(
            np.ascontiguousarray(samples, "d"),
            v.astype("d", order="C"),
            g.astype("i", order="C"),
        )
        m, _ = normals(v, g)
        ang = np.degrees(np.arccos((n[j] * m[i]).sum(1).clip(-1, 1)))
        return d, ang

    d, u = dist(p, f, v, g)
    t, w = dist(v, g, p, f)
    return np.r_[d, t], np.r_[u, w]


def texnormal(y):
    xy = y[..., 4:6].astype("f") / 127.5 - 1
    return norm(np.dstack((xy, np.sqrt(np.maximum(0, 1 - np.sum(xy**2, 2))))))


def matmetrics(ref, y, mask):
    a = ref.astype("f") / 255
    b = y.astype("f") / 255
    deg = np.degrees(np.arccos(np.sum(texnormal(ref) * texnormal(y), 2).clip(-1, 1)))[
        mask
    ]
    return dict(
        tex_db=ps((a - b)[mask]),
        color_db=ps((a - b)[mask, :3]),
        orm_db=ps((a - b)[mask][:, [3, 6, 7]]),
        n_angle=deg.mean(),
        n_p95=np.percentile(deg, 95),
    )
