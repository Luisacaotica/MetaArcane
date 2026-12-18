"""Read a complete MetaArcane GLB. No access to the generator's internal arrays."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def read(data):
    magic, version, total, size = struct.unpack_from("<4sIII", data)
    if (magic, version, total) != (b"glTF", 2, len(data)):
        raise ValueError("Bad GLB")
    doc = json.loads(data[20 : 20 + size])

    def array(index):
        a = doc["accessors"][index]
        v = doc["bufferViews"][a["bufferView"]]
        dtype = np.dtype(
            {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
        )
        cols = {"VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16, "SCALAR": 1}[a["type"]]
        if "sparse" in a:
            raise ValueError("Unsupported sparse data")
        result = np.ndarray(
            (a["count"], cols),
            dtype=dtype,
            buffer=data,
            offset=28 + size + v.get("byteOffset", 0) + a.get("byteOffset", 0),
            strides=(v.get("byteStride", dtype.itemsize * cols), dtype.itemsize),
        )
        if a.get("normalized"):
            return result / np.iinfo(dtype).max
        return result

    return doc, array


def norm(x):
    return np.linalg.norm(x, axis=-1)


def vectors(p, f):
    a, b, c = p[f].transpose(1, 0, 2)
    return b - a, c - a


def area(p, f):
    return norm(np.cross(*vectors(p, f)))


def uv_audit(p, f, uv, ratio, names, ids, w, eye_y):
    # Singular values of the UV differential defined on an orthonormal rest tangent pair.
    u, v = vectors(uv * [ratio, 1.0], f)
    a, b = vectors(p, f)
    len_a = norm(a)
    area3 = norm(np.cross(a, b))
    h = area3 / np.maximum(len_a, 1e-15)
    t0 = u / np.maximum(len_a[:, None], 1e-15)
    t1 = (v - t0 * ((a * b).sum(1) / np.maximum(len_a, 1e-15))[:, None]) / np.maximum(
        h[:, None], 1e-15
    )
    sv = np.linalg.svd(np.stack([t0, t1], 2), compute_uv=False)
    stretch = sv[:, 0] / np.maximum(1e-15, sv[:, 1])
    collapsed = sv[:, 1] < 1e-8
    dominant = ids[np.arange(len(p)), np.argmax(w, axis=1)]
    arm = np.array([n.startswith(("UpperArm", "Forearm", "Hand")) for n in names])[
        dominant
    ]
    leg = np.array([n.startswith(("Shin", "Thigh", "Foot")) for n in names])[dominant]
    mid = p[f].mean(1)
    regions = {
        "all": np.ones(len(f), bool),
        "neck": (mid[:, 1] > eye_y - 0.094)
        & (mid[:, 1] < eye_y + 0.01)
        & (abs(mid[:, 0]) < 0.086),
        "head": (mid[:, 1] > eye_y + 0.01),
        "arms": arm[f].any(1),
        "legs": leg[f].any(1),
    }
    regions["torso"] = ~np.logical_or.reduce(list(regions.values())[1:])
    result = {}
    for name, sel in regions.items():
        valid = sel & ~collapsed
        result[name] = dict(
            faces=int(sel.sum()),
            zero=int(collapsed[sel].sum()),
            over4x=int((stretch[valid] > 4).sum()),
            p95=round(float(np.quantile(stretch[valid], 0.95)), 2)
            if valid.any()
            else None,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("local/qa"))
    args = parser.parse_args()
    if not 1 <= args.steps <= 1000:
        parser.error("steps must be 1..1000")
    args.out.mkdir(parents=True, exist_ok=True)
    data = args.file.read_bytes()
    doc, arr = read(data)
    node = next(
        n
        for n in doc["nodes"]
        if "mesh" in n and doc["meshes"][n["mesh"]]["name"] == "Face"
    )
    mesh = doc["meshes"][node["mesh"]]
    if len(mesh["primitives"]) != 1:
        raise ValueError("Expected the single Face primitive for the combined skin")
    prim = mesh["primitives"][0]
    attr = {k: arr(i) for k, i in prim["attributes"].items()}
    p = attr["POSITION"].astype(float)
    uv = attr["TEXCOORD_0"].astype(float)
    f = arr(prim["indices"]).reshape(-1, 3).astype(int)
    ids, w = attr["JOINTS_0"], attr["WEIGHTS_0"].astype(float)
    if not all(np.isfinite(v).all() for v in attr.values()):
        raise ValueError("Invalid attributes")
    mat = doc["materials"][prim["material"]]["pbrMetallicRoughness"]
    tex = doc["textures"][mat["baseColorTexture"]["index"]]
    image = doc["images"][tex["source"]]
    v = doc["bufferViews"][image["bufferView"]]
    offset = 28 + struct.unpack_from("<I", data, 12)[0] + v["byteOffset"]
    tw, th = struct.unpack_from(">II", data, offset + 16)
    skin = doc["skins"][node["skin"]]
    nodes = doc["nodes"]
    names = [nodes[k]["name"] for k in skin["joints"]]
    inv = (
        arr(skin["inverseBindMatrices"])
        .astype(float)
        .reshape(-1, 4, 4)
        .transpose(0, 2, 1)
    )
    world = np.linalg.inv(inv)
    if not all(np.allclose(m[:3, :3], np.eye(3)) for m in world):
        raise ValueError("Expected translation-only bind pose")
    children = {
        nodes[k]["name"]: [nodes[c]["name"] for c in nodes[k].get("children", [])]
        for k in skin["joints"]
    }

    def descend(name):
        return [name] + [
            member for child in children[name] for member in descend(child)
        ]

    rest = area(p, f)
    result = {
        "sha256": hashlib.sha256(data).hexdigest(),
        "vertices": len(p),
        "triangles": len(f),
        "zero_area": int((rest <= 1e-13).sum()),
        "bad_weights": int(((abs(w.sum(1) - 1) > 1e-5) | (w.min(1) < 0)).sum()),
        "uv": uv_audit(
            p, f, uv, tw / th, names, ids, w, world[names.index("Head"), 1, 3]
        ),
        "poses": {},
        "morphs": {},
    }
    errors = []
    uvA, uvB = vectors(uv, f)
    sign = np.sign(uvA[:, 0] * uvB[:, 1] - uvA[:, 1] * uvB[:, 0])
    # Neighbors sharing the same exported edge must map to opposite
    # sides in UV. Wholly mirrored charts are allowed.
    edges = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, inv_edge, count = np.unique(
        edges, axis=0, return_counts=True, return_inverse=True
    )
    signed = np.bincount(inv_edge.ravel(), weights=np.tile(sign, 3))
    result["fold_edges"] = int(
        (
            (count == 2)
            & (abs(signed) == 0)
            & (np.bincount(inv_edge.ravel(), weights=np.tile(abs(sign), 3)) == 2)
        ).sum()
    )
    if result["fold_edges"]:
        errors.append("Folded UV neighbors")
    # Position duplicates should receive identical offsets and weights at a UV seam.
    _, first, inv = np.unique(p, axis=0, return_index=True, return_inverse=True)
    first = first[inv.ravel()]
    duplicate = first != np.arange(len(p))
    matrix = np.zeros((len(p), len(names)))
    np.add.at(matrix, (np.arange(len(p))[:, None], ids), w)
    result["coincident_vertices"] = int(duplicate.sum())
    result["inconsistent_weights"] = int(
        (np.abs(matrix - matrix[first]).max(1) > 1e-5).sum()
    )
    if result["inconsistent_weights"]:
        errors.append("Skin weights split")
    if ((uv < 0) | (uv > 1)).any():
        errors.append("UV outside unit tile")
    if np.any(w < 0) or np.any(w > 1):
        errors.append("Out of range weights")

    if result["zero_area"] or result["bad_weights"]:
        errors.append("Invalid geometry or skin weights")
    for key, stats in result["uv"].items():
        print(key, stats)
        if stats["zero"] or stats["over4x"] > 0.05 * stats["faces"]:
            errors.append("UVs " + key)
    # In a one-joint pose, child bones inherit the same pivoted rigid transform.
    cases = [("Head", "y", 55), ("Neck", "z", 26), ("Spine", "x", 31)]
    for side, s in [("L", 1), ("R", -1)]:
        cases.extend(
            [
                (name + side, axis, degrees)
                for name, axis, degrees in [
                    ("UpperArm", "z", 95 * s),
                    ("Forearm", "x", -92),
                    ("Hand", "y", 42 * s),
                    ("Thigh", "x", -73),
                    ("Shin", "x", 94),
                    ("Foot", "x", -32),
                ]
            ]
        )
    samples = []
    for name, axis, degrees in cases:
        weight = (w * np.isin(ids, [names.index(k) for k in descend(name)])).sum(1)
        pivot = world[names.index(name), :3, 3]
        mask = (np.ptp(weight[f], axis=1) > 1e-7) & (rest > 1e-13)
        faces = f[mask]
        if not len(faces):
            errors.append("No transition " + name)
            continue
        worst = 0
        for angle in np.linspace(0, degrees, args.steps + 1)[1:]:
            rot = Rotation.from_euler(axis, angle, degrees=True)
            posed = p + weight[:, None] * (rot.apply(p - pivot) - (p - pivot))
            ratio = area(posed, faces) / rest[mask]
            bad = (ratio < 0.25) | (ratio > 3)
            worst = max(worst, int(bad.sum()))
            samples.append(
                [
                    name,
                    round(float(angle), 2),
                    int(bad.sum()),
                    float(ratio.min()),
                    float(ratio.max()),
                ]
            )
        result["poses"][name] = dict(tested=len(faces), worst=worst)
        if worst:
            errors.append("Area distortion " + name)
    print(
        "Poses with outliers",
        [(k, v["worst"]) for k, v in result["poses"].items() if v["worst"]],
    )
    result["samples"] = samples
    for name, target in zip(
        mesh["extras"]["targetNames"], prim["targets"], strict=True
    ):
        delta = arr(target["POSITION"])
        moving = norm(delta) > 1e-5
        mask = moving[f].any(1) & (rest > 1e-13)
        ratio = area(p + delta, f[mask]) / rest[mask]
        torn = int((norm(delta[duplicate] - delta[first[duplicate]]) > 1e-6).sum())
        if torn:
            errors.append("Morph split " + name)
        result["morphs"][name] = dict(
            torn=torn, moving=int(moving.sum()), collapsed=int((ratio < 0.05).sum())
        )
        if not moving.any() or (ratio < 0.05).any():
            errors.append("Morph " + name)
    if len(result["morphs"]) != 52:
        errors.append("Morph count")
    print(
        "UV fold edges",
        result["fold_edges"],
        "coincident copies",
        result["coincident_vertices"],
        "skin mismatches",
        result["inconsistent_weights"],
    )
    result["failures"] = errors
    (args.out / "audit.json").write_text(json.dumps(result, indent=2))
    print(
        "FAIL" if errors else "PASS",
        len(samples),
        "pose samples",
        len(result["morphs"]),
        "targets",
        errors,
    )
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
