"""RTX 5060 Ti OpenGL 4.30 Hardware Full-PBR + Clearcoat + Emissive + Alpha + BC7/BC5/FNTC Renderer."""

from __future__ import annotations

import ctypes
import sys
import math
from pathlib import Path
from typing import Any

import moderngl as gl
import numpy as np
from PIL import Image

import glb_scene as G


GL_COMPRESSED_RGBA_BPTC_UNORM = 0x8E8C
GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM = 0x8E8D
GL_COMPRESSED_RED_RGTC1 = 0x8DBB
GL_COMPRESSED_RG_RGTC2 = 0x8DBD


PBR_VERT = """
#version 430 core
in vec3 in_pos;
in vec3 in_norm;
in vec4 in_tan;
in vec2 in_uv;

uniform mat4 u_mvp;

out vec3 v_pos;
out vec3 v_norm;
out vec4 v_tan;
out vec2 v_uv;

void main() {
    v_pos = in_pos;
    v_norm = in_norm;
    v_tan = in_tan;
    v_uv = in_uv;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""


PBR_FRAG = """
#version 430 core
in vec3 v_pos;
in vec3 v_norm;
in vec4 v_tan;
in vec2 v_uv;

uniform vec3 u_eye;
uniform vec3 u_light_dir0;
uniform vec3 u_light_col0;
uniform vec3 u_light_dir1;
uniform vec3 u_light_col1;
uniform float u_ambient;
uniform float u_exposure;

uniform int u_mode; // 0 = raw RGBA maps (base sRGB, norm RG/RGB, ORM), 1 = FNTC B0 dual-chain BC7 (F0 + F1), 2 = FNTC+GeoCond
uniform vec4 u_base_factor;
uniform float u_metal_factor;
uniform float u_rough_factor;
uniform float u_norm_scale;
uniform float u_occ_strength;
uniform vec3 u_em_factor;
uniform float u_cc_factor;
uniform float u_cc_rough;
uniform int u_has_norm;
uniform int u_has_orm;
uniform int u_has_em;
uniform int u_has_cc;
uniform int u_alpha_mask;
uniform float u_alpha_cutoff;

// Standard map bindings (mode 0) or FNTC feature bindings (mode 1/2)
layout(binding = 0) uniform sampler2D u_tex_base_or_f0;
layout(binding = 1) uniform sampler2D u_tex_norm_or_f1;
layout(binding = 2) uniform sampler2D u_tex_orm_or_geo;
layout(binding = 3) uniform sampler2D u_tex_em;
layout(binding = 4) uniform sampler2D u_tex_cc;

// FNTC affine decoder head weights (supports up to 12 inputs -> 8 PBR channels)
uniform vec4 u_w0[8]; // weights for F0 (ch 0..3)
uniform vec4 u_w1[8]; // weights for F1 (ch 4..7)
uniform vec4 u_wg[8]; // weights for optional G_uv (mode 2)
uniform float u_bias[8];

out vec4 fragColor;

float srgb_to_lin_1(float c) {
    return (c <= 0.04045) ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4);
}
vec3 srgb_to_lin(vec3 c) {
    return vec3(srgb_to_lin_1(c.x), srgb_to_lin_1(c.y), srgb_to_lin_1(c.z));
}
float lin_to_srgb_1(float c) {
    c = clamp(c, 0.0, 1.0);
    return (c <= 0.0031308) ? (c * 12.92) : (1.055 * pow(max(c, 1e-6), 1.0 / 2.4) - 0.055);
}

float D_GGX(float ndh, float r) {
    float a = max(r * r, 0.002);
    float a2 = a * a;
    float d = (ndh * ndh) * (a2 - 1.0) + 1.0;
    return a2 / max(3.14159265 * d * d, 1e-6);
}
float G_Smith(float ndv, float ndl, float r) {
    float k = ((r + 1.0) * (r + 1.0)) / 8.0;
    float gv = ndv / (ndv * (1.0 - k) + k);
    float gl = ndl / (ndl * (1.0 - k) + k);
    return gv * gl;
}
vec3 F_Schlick(float cosT, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosT, 0.0, 1.0), 5.0);
}

vec3 eval_light(vec3 L, vec3 Lcol, vec3 N, vec3 V, vec3 albedo, float rough, float metal, float cc_mask) {
    vec3 H = normalize(L + V);
    float ndl = max(dot(N, L), 0.0);
    if (ndl <= 0.0) return vec3(0.0);
    float ndv = max(dot(N, V), 1e-4);
    float ndh = max(dot(N, H), 0.0);
    float hdv = max(dot(H, V), 0.0);

    vec3 F0 = mix(vec3(0.04), albedo, metal);
    vec3 F = F_Schlick(hdv, F0);
    float D = D_GGX(ndh, rough);
    float G = G_Smith(ndv, ndl, rough);
    vec3 spec = (D * G * F) / max(4.0 * ndv * ndl, 1e-4);
    vec3 kD = (1.0 - F) * (1.0 - metal);
    vec3 diff = kD * albedo / 3.14159265;
    vec3 col = (diff + spec) * Lcol * ndl;

    // Clearcoat lobe
    float cc = u_cc_factor * cc_mask;
    if (cc > 0.001) {
        float Fc = 0.04 + 0.96 * pow(1.0 - hdv, 5.0);
        float Dc = D_GGX(ndh, max(u_cc_rough, 0.02));
        float Gc = G_Smith(ndv, ndl, max(u_cc_rough, 0.02));
        float sc = (Dc * Gc * Fc) / max(4.0 * ndv * ndl, 1e-4);
        col = col * (1.0 - cc * Fc) + vec3(cc * sc) * Lcol * ndl;
    }
    return col;
}

void main() {
    vec3 base_srgb;
    float alpha = u_base_factor.a;
    float ao = 1.0;
    vec2 nxy = vec2(0.5);
    float rough = u_rough_factor;
    float metal = u_metal_factor;

    if (u_mode == 0) {
        vec4 btex = texture(u_tex_base_or_f0, v_uv);
        base_srgb = btex.rgb;
        alpha *= btex.a;
        if (u_alpha_mask == 1 && alpha < u_alpha_cutoff) discard;
        if (u_has_norm == 1) {
            nxy = texture(u_tex_norm_or_f1, v_uv).rg;
        }
        if (u_has_orm == 1) {
            vec3 orm = texture(u_tex_orm_or_geo, v_uv).rgb;
            ao = orm.r;
            rough *= orm.g;
            metal *= orm.b;
        }
    } else {
        // Sample quantized BC7 feature textures and un-map [0, 1] -> [-255/512, 0.5]
        vec4 f0 = (texture(u_tex_base_or_f0, v_uv) - 0.5) * (255.0 / 256.0);
        vec4 f1 = (texture(u_tex_norm_or_f1, v_uv) - 0.5) * (255.0 / 256.0);
        vec4 fg = (u_mode == 2) ? texture(u_tex_orm_or_geo, v_uv) : vec4(0.0);
        float ch[8];
        for (int i = 0; i < 8; ++i) {
            float val = dot(f0, u_w0[i]) + dot(f1, u_w1[i]) + u_bias[i];
            if (u_mode == 2) val += dot(fg, u_wg[i]);
            ch[i] = clamp(val, 0.0, 1.0);
        }
        base_srgb = vec3(ch[0], ch[1], ch[2]);
        ao = ch[3];
        nxy = vec2(ch[4], ch[5]);
        rough = ch[6] * u_rough_factor;
        metal = ch[7] * u_metal_factor;
    }

    vec3 albedo = srgb_to_lin(base_srgb) * u_base_factor.rgb;
    vec3 Ngeom = normalize(v_norm);
    vec3 N = Ngeom;
    if (u_has_norm == 1) {
        vec3 T = normalize(v_tan.xyz - Ngeom * dot(Ngeom, v_tan.xyz));
        vec3 B = cross(Ngeom, T) * v_tan.w;
        vec2 txy = (nxy * 2.0 - 1.0) * u_norm_scale;
        float nz = sqrt(max(1.0 - dot(txy, txy), 0.0));
        N = normalize(T * txy.x + B * txy.y + Ngeom * nz);
    }

    vec3 V = normalize(u_eye - v_pos);
    float occ = mix(1.0, ao, u_occ_strength);
    float cc_m = (u_has_cc == 1) ? texture(u_tex_cc, v_uv).r : 1.0;

    vec3 color = albedo * (u_ambient * occ);
    color += eval_light(normalize(u_light_dir0), u_light_col0, N, V, albedo, rough, metal, cc_m) * mix(0.65, 1.0, occ);
    color += eval_light(normalize(u_light_dir1), u_light_col1, N, V, albedo, rough, metal, cc_m) * mix(0.65, 1.0, occ);

    if (u_has_em == 1) {
        vec3 em = srgb_to_lin(texture(u_tex_em, v_uv).rgb) * u_em_factor;
        color += em;
    } else if (length(u_em_factor) > 0.001 && u_has_orm == 0) {
        // Hologram-like unlit additive/emissive tint
        color += albedo * 0.5 + u_em_factor * 0.6;
    }

    // Simple Filmic/Reinhard exposure + linear->sRGB output
    color = color * u_exposure;
    color = color / (1.0 + color);
    vec3 out_srgb = vec3(lin_to_srgb_1(color.x), lin_to_srgb_1(color.y), lin_to_srgb_1(color.z));
    fragColor = vec4(out_srgb, alpha);
}
"""


def _perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def _look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f = f / max(np.linalg.norm(f), 1e-8)
    s = np.cross(f, up)
    s = s / max(np.linalg.norm(s), 1e-8)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -np.dot(s, eye)
    m[1, 3] = -np.dot(u, eye)
    m[2, 3] = np.dot(f, eye)
    return m


def compute_camera_rig(posed_prims: list[dict[str, Any]]) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
    """Build deterministic dev (front_full, arm_closeup, head_grazing) and held (back_3q, leg_wing_closeup) cameras."""
    all_p = np.vstack([p["pos"] for p in posed_prims])
    lo = all_p.min(axis=0)
    hi = all_p.max(axis=0)
    ctr = 0.5 * (lo + hi)
    diag = max(float(np.linalg.norm(hi - lo)), 1e-4)
    # Character upright Y-extent
    h_span = max(float(hi[1] - lo[1]), 1e-4)
    return {
        "front_full": (ctr + np.array([0.0, 0.08 * h_span, 1.35 * diag], np.float32), ctr, 38.0),
        "arm_closeup": (ctr + np.array([0.38 * diag, 0.14 * h_span, 0.55 * diag], np.float32), ctr + np.array([0.12 * diag, 0.08 * h_span, 0.0], np.float32), 28.0),
        "head_grazing": (ctr + np.array([-0.48 * diag, 0.36 * h_span, 0.28 * diag], np.float32), ctr + np.array([0.0, 0.28 * h_span, 0.0], np.float32), 26.0),
        "back_3q": (ctr + np.array([0.85 * diag, 0.22 * h_span, -1.05 * diag], np.float32), ctr, 38.0),
        "leg_wing_closeup": (ctr + np.array([-0.42 * diag, -0.15 * h_span, 0.62 * diag], np.float32), ctr + np.array([0.0, -0.12 * h_span, 0.0], np.float32), 30.0),
    }


def compute_lighting(preset: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    if preset == "key_fill":
        return (
            np.array([0.5, 0.8, 0.6], np.float32), np.array([2.6, 2.5, 2.4], np.float32),
            np.array([-0.7, 0.2, 0.5], np.float32), np.array([0.8, 0.9, 1.1], np.float32),
            0.22,
        )
    # grazing_rim: strong side/back grazing highlights on metallic/clearcoat robot armor
    return (
        np.array([-0.92, 0.35, -0.15], np.float32), np.array([3.6, 3.2, 2.9], np.float32),
        np.array([0.85, 0.55, 0.25], np.float32), np.array([1.2, 1.5, 2.1], np.float32),
        0.12,
    )


class PBRSceneRenderer:
    """Reusable ModernGL PBR renderer supporting raw textures, hardware BC7/BC5, and on-shader FNTC."""

    def __init__(self, ctx: gl.Context, width: int = 1024, height: int = 1024):
        self.ctx = ctx
        self.width = width
        self.height = height
        self.prog = ctx.program(vertex_shader=PBR_VERT, fragment_shader=PBR_FRAG)
        self.fbo = ctx.simple_framebuffer((width, height), components=4)

    def release(self):
        self.prog.release()
        self.fbo.release()

    def upload_raw_rgba_mip_texture(self, arr_u8: np.ndarray, is_srgb: bool = False) -> gl.Texture:
        H, W, C = arr_u8.shape
        if C == 3:
            rgba = np.concatenate([arr_u8, np.full((H, W, 1), 255, dtype=np.uint8)], axis=-1)
        elif C == 1:
            rgba = np.repeat(arr_u8, 4, axis=-1)
        else:
            rgba = arr_u8
        tex = self.ctx.texture((W, H), 4, np.ascontiguousarray(rgba).tobytes())
        tex.build_mipmaps()
        tex.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
        tex.anisotropy = 8.0
        return tex

    def upload_bc_compressed_mip_texture(self, width: int, height: int, mip_blocks: list[bytes], internal_fmt: int) -> gl.Texture:
        """Upload genuine hardware BC7/BC5/BC4 compressed mip levels directly into GPU VRAM (zero expansion!)."""
        # Resolve the compressed upload entry point in the active WGL or Linux GL context.
        tex = self.ctx.texture((width, height), 4)
        tex.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
        tex.anisotropy = 8.0
        glo = tex.glo

        windows = sys.platform == "win32"
        gl_dll = ctypes.windll.opengl32 if windows else ctypes.CDLL("libGL.so.1")
        GL_TEXTURE_2D = 0x0DE1
        GL_TEXTURE_MAX_LEVEL = 0x813D
        glBindTexture = gl_dll.glBindTexture
        glTexParameteri = gl_dll.glTexParameteri

        signature = (ctypes.c_uint, ctypes.c_int, ctypes.c_uint, ctypes.c_int,
                     ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
        if windows:
            resolve = gl_dll.wglGetProcAddress
            resolve.argtypes = [ctypes.c_char_p]
            resolve.restype = ctypes.c_void_p
            address = resolve(b"glCompressedTexImage2D")
            if address in (None, 0, 1, 2, 3, ctypes.c_void_p(-1).value):
                raise RuntimeError("glCompressedTexImage2D unavailable")
            glCompressedTexImage2D = ctypes.WINFUNCTYPE(None, *signature)(address)
        else:
            glCompressedTexImage2D = gl_dll.glCompressedTexImage2D
            glCompressedTexImage2D.argtypes = signature
            glCompressedTexImage2D.restype = None

        glBindTexture(GL_TEXTURE_2D, glo)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, len(mip_blocks) - 1)
        w, h = width, height
        for lvl, blob in enumerate(mip_blocks):
            buf = ctypes.create_string_buffer(blob)
            glCompressedTexImage2D(GL_TEXTURE_2D, lvl, internal_fmt, w, h, 0, len(blob), buf)
            w = max(1, w // 2)
            h = max(1, h // 2)
        glBindTexture(GL_TEXTURE_2D, 0)
        return tex

    def render_frame(
        self,
        posed_prims: list[dict[str, Any]],
        gpu_prims: list[tuple[gl.Buffer, gl.Buffer, gl.VertexArray]],
        mat_configs: dict[int, dict[str, Any]],
        materials: list[G.MaterialSlot],
        eye: np.ndarray,
        target: np.ndarray,
        fov_deg: float,
        light_preset: str = "key_fill",
    ) -> np.ndarray:
        aspect = self.width / self.height
        dist = max(float(np.linalg.norm(np.asarray(eye) - np.asarray(target))), 1e-3)
        proj = _perspective(fov_deg, aspect, dist * 0.01, dist * 25.0)
        mv = _look_at(eye.astype(np.float32), target.astype(np.float32), np.array([0.0, 1.0, 0.0], np.float32))
        mvp = (proj @ mv).T.copy()

        d0, c0, d1, c1, amb = compute_lighting(light_preset)
        self.prog["u_mvp"].write(mvp.tobytes())
        self.prog["u_eye"].value = tuple(eye.tolist())
        self.prog["u_light_dir0"].value = tuple(d0.tolist())
        self.prog["u_light_col0"].value = tuple(c0.tolist())
        self.prog["u_light_dir1"].value = tuple(d1.tolist())
        self.prog["u_light_col1"].value = tuple(c1.tolist())
        self.prog["u_ambient"].value = float(amb)
        self.prog["u_exposure"].value = 1.0

        self.fbo.use()
        self.ctx.enable(gl.DEPTH_TEST)
        self.ctx.depth_mask = True
        self.ctx.disable(gl.BLEND)
        self.fbo.clear(0.06, 0.07, 0.09, 0.0)

        opaque_idx = [i for i, p in enumerate(posed_prims) if materials[p["material_id"]].alpha_mode != "BLEND"]
        blend_idx = [i for i, p in enumerate(posed_prims) if materials[p["material_id"]].alpha_mode == "BLEND"]

        def draw_list(indices: list[int], is_blend: bool):
            for idx in indices:
                p = posed_prims[idx]
                mt = materials[p["material_id"]]
                cfg = mat_configs[p["material_id"]]
                _vbo, _ibo, vao = gpu_prims[idx]
                if mt.double_sided:
                    self.ctx.disable(gl.CULL_FACE)
                else:
                    self.ctx.enable(gl.CULL_FACE)

                self.prog["u_mode"].value = int(cfg["mode"])
                self.prog["u_base_factor"].value = tuple(mt.base_color_factor.tolist())
                self.prog["u_metal_factor"].value = float(mt.metallic_factor)
                self.prog["u_rough_factor"].value = float(mt.roughness_factor)
                self.prog["u_norm_scale"].value = float(mt.normal_scale)
                self.prog["u_occ_strength"].value = float(mt.occlusion_strength)
                self.prog["u_em_factor"].value = tuple(mt.emissive_factor.tolist())
                self.prog["u_cc_factor"].value = float(mt.clearcoat_factor)
                self.prog["u_cc_rough"].value = float(mt.clearcoat_roughness)
                self.prog["u_alpha_mask"].value = 1 if mt.alpha_mode == "MASK" else 0
                self.prog["u_alpha_cutoff"].value = float(mt.alpha_cutoff)

                for b_idx, t_key in enumerate(("t0", "t1", "t2", "tex_em", "tex_cc")):
                    tex = cfg.get(t_key)
                    if tex is not None:
                        tex.use(location=b_idx)
                self.prog["u_has_norm"].value = 1 if cfg.get("has_norm") else 0
                self.prog["u_has_orm"].value = 1 if cfg.get("has_orm") else 0
                self.prog["u_has_em"].value = 1 if cfg.get("tex_em") is not None else 0
                self.prog["u_has_cc"].value = 1 if cfg.get("tex_cc") is not None else 0

                if cfg["mode"] in (1, 2):
                    self.prog["u_w0"].write(cfg["w0"].astype("<f4").tobytes())
                    self.prog["u_w1"].write(cfg["w1"].astype("<f4").tobytes())
                    if "wg" in cfg:
                        self.prog["u_wg"].write(cfg["wg"].astype("<f4").tobytes())
                    else:
                        self.prog["u_wg"].write(np.zeros((8, 4), dtype="<f4").tobytes())
                    self.prog["u_bias"].write(cfg["bias"].astype("<f4").tobytes())

                vao.render(gl.TRIANGLES)

        draw_list(opaque_idx, False)
        if blend_idx:
            self.ctx.enable(gl.BLEND)
            self.ctx.blend_func = (gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
            self.ctx.depth_mask = False
            draw_list(blend_idx, True)
            self.ctx.depth_mask = True
            self.ctx.disable(gl.BLEND)

        raw = self.fbo.read(components=4)
        return np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 4)[::-1].copy()

    def build_gpu_prims(self, posed_prims: list[dict[str, Any]]) -> list[tuple[gl.Buffer, gl.Buffer, gl.VertexArray]]:
        out = []
        for p in posed_prims:
            vdata = np.hstack([p["pos"], p["normals"], p["tangents"], p["uv0"]]).astype("<f4")
            vbo = self.ctx.buffer(np.ascontiguousarray(vdata).tobytes())
            ibo = self.ctx.buffer(np.ascontiguousarray(p["faces"], dtype="<u4").tobytes())
            vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f 4f 2f", "in_pos", "in_norm", "in_tan", "in_uv")], index_buffer=ibo)
            out.append((vbo, ibo, vao))
        return out
