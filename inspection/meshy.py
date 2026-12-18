"""Audit the supplied quantized Meshy files locally, in glTF scene units."""

import csv, json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

root = Path("ref3dmodel/Betterapproach")
out = Path("local/hero")
out.mkdir(exist_ok=True, parents=True)
with (root / "landmarks.csv").open() as f:
    points = {r["landmark"]: [float(r[k]) for k in "xyz"] for r in csv.DictReader(f)}
report = {}
for file in sorted(root.rglob("*.glb")):
    b = file.read_bytes()
    end = 20 + int.from_bytes(b[12:16], "little")
    doc = json.loads(b[20:end])
    node = next(n for n in doc["nodes"] if "mesh" in n)
    prim = doc["meshes"][node["mesh"]]["primitives"][0]
    a = doc["accessors"][prim["attributes"]["POSITION"]]
    view = doc["bufferViews"][a["bufferView"]]
    assert a["componentType"] == 5123 and not a.get("normalized")
    assert not any(
        "rotation" in n
        or ("matrix" in n and not np.allclose(n["matrix"], np.eye(4).ravel()))
        for n in doc["nodes"]
    )
    data = np.ndarray(
        (a["count"], 3),
        "<u2",
        b,
        end + 8 + view.get("byteOffset", 0) + a.get("byteOffset", 0),
        strides=(view.get("byteStride", 6), 2),
    )
    v = data * node["scale"] + node["translation"]
    dist = cKDTree(v).query(list(points.values()))[0]
    report[file.stem] = dict(
        triangles=doc["accessors"][prim["indices"]]["count"] // 3,
        targets=len(prim.get("targets", [])),
        skins=len(doc.get("skins", [])),
        bounds=[v.min(0).tolist(), v.max(0).tolist()],
        within_001=int(sum(dist < 0.001)),
        nearest=dict(zip(points, dist)),
    )
    print(
        file.stem,
        report[file.stem]["triangles"],
        sum(dist < 0.001),
        len(points),
        np.round(v.min(0), 2),
        np.round(v.max(0), 2),
    )
(out / "inventory.json").write_text(json.dumps(report, indent=2))
