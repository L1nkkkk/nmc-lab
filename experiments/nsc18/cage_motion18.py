"""Independent 41-pose diagnostics on candidate files. Does not modify fitted positions."""

from common18 import *


def moving(sc, scenes, t):
    world = GS.evaluate_node_world_matrices(sc, t_norm=t)
    JM = [
        np.stack([world[j] @ s.inverse_bind_matrices[k] for k, j in enumerate(s.joints)]) for s in sc.skins
    ]
    result = []
    for inst in sc.instances:
        for i, p in enumerate(sc.primitives[inst.mesh_id]):
            v = np.stack([x.primitives[inst.mesh_id][i].pos for x in scenes]).astype("f8")
            if inst.skin_id is not None and p.joints is not None:
                jm = JM[inst.skin_id]
                j = p.joints
                w = p.weights.astype("f8")
                mat = sum(w[:, k, None, None] * jm[j[:, k]] for k in range(4))
                y = np.einsum("vij,kvj->kvi", mat[:, :3, :3], v) + mat[None, :, :3, 3]
            else:
                mat = world[inst.node_id]
                y = v @ mat[:3, :3].T + mat[:3, 3]
            result.append(y.astype("f4"))
    return np.concatenate(result, axis=1).astype("f8")
