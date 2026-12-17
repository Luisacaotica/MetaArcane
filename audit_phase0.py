"""Read two pinned source files in memory and diagnose the legacy GLB. No asset import."""

import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from test_studio import inspect

ICT = "USC-ICT/ICT-FaceKit"
MH = "makehumancommunity/mpfb2"
sources = {
    ICT: (
        "da5f95a607f5e6b37755b38d3385d7f2853732e5",
        "FaceXModel/generic_neutral_mesh.obj",
        "eedbc2576d8e5ea57f55255b8f98263213a1efb5431d8bfceed1d7aef10271f9",
    ),
    MH: (
        "232321450cb8f1090efb30dd70465c6749dc94d6",
        "src/mpfb/data/3dobjs/base.obj",
        "8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c",
    ),
}


def audit_source(repo):
    rev, path, digest = sources[repo]
    data = subprocess.check_output(
        [
            "gh",
            "api",
            f"repos/{repo}/contents/{path}?ref={rev}",
            "-H",
            "Accept: application/vnd.github.raw+json",
        ]
    )
    assert hashlib.sha256(data).hexdigest() == digest, "Unexpected OBJ contents"
    lines = data.decode().splitlines()
    faces = [line.split()[1:] for line in lines if line.startswith("f ")]
    print(
        repo,
        "vertices",
        sum(line.startswith("v ") for line in lines),
        "face arities",
        Counter(map(len, faces)),
    )
    if repo == MH:
        group = None
        body = []
        for line in lines:
            if line.startswith("g "):
                group = line.split()[1]
            if group == "body" and line.startswith("f "):
                body.append(line.split()[1:])
        print(
            "body group",
            len(body),
            "faces",
            len({v.split("/")[0] for f in body for v in f}),
            "vertices",
        )
        assert len(body) == 13378 and all(len(f) == 4 for f in body)
        return
    assert all(len(f) == 4 for f in faces[:14034])
    tree = json.loads(
        subprocess.check_output(
            ["gh", "api", f"repos/{repo}/git/trees/{rev}?recursive=1"]
        )
    )
    assert not tree["truncated"]
    names = {
        Path(o["path"]).stem
        for o in tree["tree"]
        if o["path"].startswith("FaceXModel/") and o["path"].endswith(".obj")
    }
    ids = {n for n in names if n.startswith("identity")}
    expressions = names - ids - {"generic_neutral_mesh"}
    print("ICT identity", len(ids), "other non-neutral", len(expressions))
    assert len(ids) == 100 and len(expressions) == 57
    return {n.replace("_L", "Left").replace("_R", "Right") for n in expressions}


def audit_baseline():
    doc, a = inspect(Path("local/Vera_LOD0.glb").read_bytes())
    for mesh in doc["meshes"]:
        prim = mesh["primitives"][0]
        f = a(prim["indices"]).reshape(-1, 3)
        p = a(prim["attributes"]["POSITION"]).astype(float)
        tri = p[f]
        area2 = np.linalg.norm(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
        )
        edges = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        counts = np.unique(edges, axis=0, return_counts=True)[1]
        print(
            mesh["name"],
            "zero area",
            sum(area2 == 0),
            "single-use index edges",
            sum(counts == 1),
        )
    return set(doc["meshes"][0]["extras"]["targetNames"])


if __name__ == "__main__":
    targets = audit_baseline()
    names = audit_source(ICT)
    print("Unmatched after suffix conversion", sorted(targets - names))
    print("Additional source names", sorted(names - targets))
    audit_source(MH)
