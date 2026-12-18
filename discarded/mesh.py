"""Indexed parametric patches in centimetres, serialized as metre-scale glTF."""

import json
import struct

import numpy as np


def grid(n, m):
    return np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, m + 1))


def rgb(h):
    return (np.array(list(bytes.fromhex(h.strip("#")))) / 255) ** 2.2


class Mesh:
    def __init__(self):
        self.parts = []
        self.size = 0

    def add(self, x, y, z, c, tag="", bone="Head", flip=False):
        p = np.stack(np.broadcast_arrays(x, y, z), -1)
        idx = np.arange(self.size, self.size + p.shape[0] * p.shape[1]).reshape(
            p.shape[:2]
        )
        a, b, d, e = [
            t.reshape(-1)
            for t in (idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:])
        ]
        f = np.vstack([np.stack([a, b, d], 1), np.stack([d, b, e], 1)])
        if flip:
            f = f[:, ::-1]
        self.size += idx.size
        self.parts.append(
            (
                p.reshape(-1, 3),
                np.broadcast_to(c, p.shape).reshape(-1, 3),
                f,
                np.full(idx.size, tag),
                np.full(idx.size, bone),
            )
        )

    def arrays(self):
        p, c, f, t, b = map(np.concatenate, zip(*self.parts))
        n = np.zeros_like(p)
        tri = p[f]
        face = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        for col in f.T:
            np.add.at(n, col, face)
        mag = np.linalg.norm(n, axis=1)
        n[mag < 1e-10] = [0, 0, 1]
        n /= np.linalg.norm(n, axis=1)[:, None]
        return p, c.clip(0, 1), f, n, t, b


def export(meshes, bones, morphs, clip=None, couple_jaw=False):
    buf = bytearray()
    doc = dict(
        asset=dict(version="2.0", generator="MetaArcane"),
        scene=0,
        scenes=[dict(nodes=[0])],
        nodes=[],
        skins=[],
        meshes=[],
        accessors=[],
        bufferViews=[],
        materials=[
            dict(
                doubleSided=True,
                pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=0.85),
            )
        ],
    )

    if all(hasattr(mesh, "png") for mesh in meshes.values()):
        doc["materials"] = []
        from pathlib import Path

        doc["asset"]["copyright"] = (
            Path(__file__).parent / "assets" / "ICT-LICENSE.txt"
        ).read_text()

    def put(a, kind="VEC3", dtype="f", bounds=False):
        a = np.ascontiguousarray(a, dtype=dtype)
        view = dict(buffer=0, byteOffset=len(buf), byteLength=a.nbytes)
        if kind.startswith("VEC"):
            view["target"] = 34962
        elif dtype == "I":
            view["target"] = 34963
        doc["bufferViews"].append(view)
        buf.extend(a.tobytes())
        buf.extend(bytes(-len(buf) % 4))
        acc = dict(
            bufferView=len(doc["bufferViews"]) - 1,
            componentType={"f": 5126, "H": 5123, "I": 5125}[dtype],
            count=len(a),
            type=kind,
        )
        if bounds:
            acc.update(
                min=np.atleast_1d(a.min(0)).tolist(),
                max=np.atleast_1d(a.max(0)).tolist(),
            )
        doc["accessors"].append(acc)
        return len(doc["accessors"]) - 1

    nodes = doc["nodes"]
    keys = list(bones)
    inv = []
    for name, (parent, pos) in bones.items():
        v = np.array(pos) * 0.01
        mat = np.eye(4)
        mat[3, :3] = -v
        inv.append(mat.flatten())
        if parent:
            nodes[keys.index(parent)].setdefault("children", []).append(len(nodes))
            v -= np.array(bones[parent][1]) * 0.01
        nodes.append(dict(name=name, translation=v.tolist()))
    doc["skins"].append(
        dict(
            joints=list(range(len(keys))),
            inverseBindMatrices=put(inv, "MAT4"),
            skeleton=0,
        )
    )
    for name, mesh in meshes.items():
        p, c, f, n, t, b = mesh.arrays()
        joints = np.zeros((len(p), 4), int)
        w = np.zeros_like(joints, float)
        w[:, 0] = 1
        for i, key in enumerate(keys):
            mask = b == key
            joints[mask, 0] = i
            parent, pos = bones[key]
            if parent and key != "Head":
                dist = np.linalg.norm(p[mask] - pos, axis=1)
                joints[mask, 1] = keys.index(parent)
                w[mask, 1] = 0.5 * np.clip(1 - dist / 10, 0, 1)
                w[mask, 0] = 1 - w[mask, 1]
        neck = (b == "Chest") & (p[:, 1] > bones["Neck"][1][1])
        joints[neck, 1] = keys.index("Neck")
        w[neck, 1] = np.clip((p[neck, 1] - bones["Neck"][1][1]) / 7, 0, 1)
        w[neck, 0] = 1 - w[neck, 1]
        joints[w == 0] = 0
        if hasattr(mesh, "weights"):
            joints, w = mesh.weights
        attrs = dict(
            POSITION=put(p * 0.01, bounds=True),
            NORMAL=put(n),
            COLOR_0=put(c),
            JOINTS_0=put(joints, "VEC4", "H"),
            WEIGHTS_0=put(w, "VEC4"),
        )
        prim = dict(attributes=attrs, indices=put(f.ravel(), "SCALAR", "I"), material=0)
        data = dict(name=name, primitives=[prim])
        if hasattr(mesh, "png"):
            images = doc.setdefault("images", [])
            textures = doc.setdefault("textures", [])
            images.append(
                dict(bufferView=len(doc["bufferViews"]), mimeType="image/png")
            )
            doc["bufferViews"].append(
                dict(buffer=0, byteOffset=len(buf), byteLength=len(mesh.png))
            )
            buf.extend(mesh.png)
            buf.extend(bytes(-len(buf) % 4))
            textures.append(dict(source=len(images) - 1, sampler=len(images) - 1))
            doc.setdefault("samplers", []).append(
                dict(
                    wrapS=33071,
                    wrapT=33071,
                    minFilter=9987,
                    magFilter=9729,
                )
            )
            mat = dict(
                name=name,
                doubleSided=True,
                pbrMetallicRoughness=dict(
                    metallicFactor=0,
                    roughnessFactor=0.9,
                    baseColorTexture=dict(index=len(textures) - 1),
                ),
            )
            if getattr(mesh, "masked", False):
                mat.update(alphaMode="MASK", alphaCutoff=0.38)
            prim["material"] = len(doc["materials"])
            doc["materials"].append(mat)
            uv = np.full((len(p), 2), 0.004)
            uv[t == "skin"] = mesh.uv
            attrs["TEXCOORD_0"] = put(uv, "VEC2")
        if name == "Face" or hasattr(mesh, "targets"):
            targets = mesh.targets if hasattr(mesh, "targets") else morphs(p, t)
            if clip and hasattr(mesh, "targets"):
                doc["animations"][0]["channels"].append(
                    dict(sampler=0, target=dict(node=len(nodes), path="weights"))
                )
            elif clip:
                from motion import read_clip

                times, frames = read_clip(clip, list(targets))
                if couple_jaw:
                    names = list(targets)
                    frames[:, names.index("jawOpen")] *= (
                        1 - frames[:, names.index("mouthClose")]
                    )
                doc["animations"] = [
                    dict(
                        name="Capture",
                        samplers=[
                            dict(
                                input=put(times, "SCALAR", bounds=True),
                                output=put(frames.ravel(), "SCALAR"),
                                interpolation="LINEAR",
                            )
                        ],
                        channels=[
                            dict(
                                sampler=0, target=dict(node=len(nodes), path="weights")
                            )
                        ],
                    )
                ]
            data.update(
                extras=dict(targetNames=list(targets)), weights=[0] * len(targets)
            )
            prim["targets"] = [
                dict(POSITION=put(d * 0.01, bounds=True)) for d in targets.values()
            ]
        doc["scenes"][0]["nodes"].append(len(nodes))
        nodes.append(dict(name=name, mesh=len(doc["meshes"]), skin=0))
        doc["meshes"].append(data)
    doc["buffers"] = [dict(byteLength=len(buf))]
    j = json.dumps(doc, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    return (
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(j) + len(buf), len(j), b"JSON")
        + j
        + struct.pack("<I4s", len(buf), b"BIN\0")
        + buf
    )
