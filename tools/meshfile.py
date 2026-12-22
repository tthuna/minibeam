"""Format .mesh lu par src/render.rs : groupes par texture, sommets entrelacés, indices u32."""
import struct
import numpy as np


class Mesh:
    def __init__(self):
        self.groups = {}

    def tri(self, tex, p, n, uv, color=(1, 1, 1), mat=0.0, dark=(0, 0, 0)):
        """p, n : 3 points et 3 normales ; mat : identifiant de matière (voir le shader) ; dark : ombre des creux, de 0 à 1."""
        self.groups.setdefault(tex, []).append(
            [[*p[i], *n[i], *uv[i], *color, mat, dark[i]] for i in range(3)]
        )

    def quad(self, tex, a, b, c, d, uv=((0, 0), (1, 0), (1, 1), (0, 1)), color=(1, 1, 1), mat=0.0, n=None):
        if n is None:
            n = np.cross(np.subtract(b, a), np.subtract(c, a))
            n = n / max(np.linalg.norm(n), 1e-9)
        self.tri(tex, (a, b, c), (n, n, n), (uv[0], uv[1], uv[2]), color, mat)
        self.tri(tex, (a, c, d), (n, n, n), (uv[0], uv[2], uv[3]), color, mat)

    def box(self, tex, center, half, yaw=0.0, color=(1, 1, 1), mat=0.0, uvscale=None):
        c, s = np.cos(yaw), np.sin(yaw)
        ax = [np.array([c, 0, -s]) * half[0], np.array([0.0, 1, 0]) * half[1], np.array([s, 0, c]) * half[2]]
        center = np.asarray(center, float)
        for i, j, k in ((0, 2, 1), (2, 0, 1), (1, 0, 2)):
            for sign in (1, -1):
                n = ax[i] * sign
                u, v = ax[j], ax[k]
                if np.dot(np.cross(u, v), n) < 0:
                    u = -u
                w, h = (2 * half[j] / uvscale, 2 * half[k] / uvscale) if uvscale else (1, 1)
                o = center + n
                self.quad(tex, o - u - v, o + u - v, o + u + v, o - u + v, ((0, h), (w, h), (w, 0), (0, 0)), color, mat)

    def write(self, path):
        verts, index, groups = [], [], []
        base = first = 0
        for tex, tris in sorted(self.groups.items()):
            v = np.asarray(tris, np.float32).reshape(-1, 13)
            # Positions au centième de millimètre : plus grossières, elles font onduler les reflets
            u, inv = np.unique(np.round(v, 5), axis=0, return_inverse=True)
            verts.append(u)
            index.append(inv.reshape(-1).astype(np.uint32) + base)
            groups.append((tex, first, len(v)))
            base += len(u)
            first += len(v)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", len(groups), base, first))
            for g in groups:
                f.write(struct.pack("<III", *g))
            v = np.concatenate(verts)
            # Compact : position et uv en f32, normale et couleur + matière en octets (28 octets par sommet)
            out = np.zeros(len(v), [("pos", "<f4", 3), ("uv", "<f4", 2), ("n", "u1", 4), ("c", "u1", 4)])
            out["pos"], out["uv"] = v[:, :3], v[:, 6:8]
            out["n"][:, :3] = np.round(v[:, 3:6] * 127 + 128)
            out["n"][:, 3] = np.round(v[:, 12] * 240)  # au-delà : pièce mobile des phares, voir le shader
            out["c"][:, :3] = np.round(np.clip(v[:, 8:11], 0, 1) * 255)
            out["c"][:, 3] = v[:, 11]
            f.write(out.tobytes())
            f.write(np.concatenate(index).astype("<u4").tobytes())
        print(path, "sommets", base, "triangles", first // 3)
