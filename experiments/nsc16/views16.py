"""NSC16 camera protocol. Pose and crop coordinates are fixed by the reference."""
from common16 import np, require
import render14 as R

PROTOCOL = 'nsc16-views-v2'
SIZE = (3840, 2160)
POSE = .25

# Pose .25, world coordinates: target, eye offset, vertical FOV in degrees, light.
# WarriorGirl's detached cover is 1,069 units above the top of the body.
# Frame it separately without modifying the scene, its transforms or its AABB.
WARRIOR = {
    'front_full':  ((-24, 226, 0), (0, 35, 795), 38, 'key_fill'),
    'face_armor':  ((-31, 395, 10), (47, 11, 201), 27, 'key_fill'),
    'sting_glove': ((-82, 297, 3), (-72, 28, 182), 29, 'key_fill'),
    'leg_armor':   ((22, 177, 13), (115, 12, 234), 39, 'grazing_rim'),
    'cover':       ((210, 1840, -340), (0, 50, 1530), 38, 'key_fill'),
    'back_3q':     ((-20, 225, -5), (460, 72, -689), 38, 'grazing_rim'),
}

def keys(name):
    if name == 'WarriorGirl':
        return tuple(WARRIOR)
    near = tuple(R.NEAR.get(name.removesuffix('-4K'), ())) or ('arm_closeup', 'leg_wing_closeup')
    return ('front_full', *near, 'back_3q')

def plan(name, reference):
    if name == 'WarriorGirl':
        out = {}
        for key, (p, d, fov, light) in WARRIOR.items():
            target = np.array(p, 'f4')
            out[key] = ((target + np.array(d, 'f4'), target, fov), light)
        return out
    cams = R.cameras(name, reference)
    rim = ('horn', 'plate', 'leg_wing_closeup', 'back_3q')
    return {k: (cams[k], 'grazing_rim' if k in rim else 'key_fill') for k in keys(name)}

def counts(ref, rec):
    a = ref[:, :, 3] > 0
    b = rec[:, :, 3] > 0
    shared = int((a & b).sum())
    return dict(gt_px=int(a.sum()), decoded_px=int(b.sum()), shared_px=shared,
                shared_fraction=shared / a.size)

def check_rows(rows, name=None):
    if name is not None:
        require(tuple(v['view'] for v in rows) == keys(name), f'{name}: missing, reordered or unexpected camera')
    for v in rows:
        if not (v['valid'] and v['roi_valid'] and v['albedo_mae_u8'] >= 0):
            raise ValueError(
                f"invalid view {name or ''}/{v.get('view', '?')} "
                f"frame={v['valid']} roi={v['roi_valid']} "
                f"shared_px={v.get('shared_px')} roi_shared_px={v.get('roi_shared_px')} "
                f"box={v.get('box')} albedo_mae_u8={v['albedo_mae_u8']}")
