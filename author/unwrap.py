"""Blender 4.3 offline UV authoring. Work in the original quad domain."""

import bpy
import numpy as np
from pathlib import Path
import runpy

bpy.ops.wm.read_factory_settings(use_empty=True)
m = np.load("assets/master.npz")
p, q = m["p"], m["q"]
charts = np.load("local/seams.npz")
ids = charts["ids"]
nh, nb = map(int, (charts["nh"], charts["nb"]))
# Keep the entire welded neck in a single chart, cut only down the back.
center = p[q].mean(1)
neck = (
    (center[:, 1] < -11.8)
    & (center[:, 1] > -19.9)
    & (center[:, 2] < 5)
    & (np.arange(len(q)) < nh + nb + 64)
)
ids[neck] = 500000 + q[neck]
back = neck & (center[:, 2] < -2) & (center[:, 0] < 0)
ids[back] += 100000 * (p[q[back], 0] >= 0)
# Unwrap at the current neck length.
t = np.clip((p[:, 1] + 22) / 10.5, 0, 1)
p[:, 1] -= 2.1 * t * t * (3 - 2 * t)
mesh = bpy.data.meshes.new("Cage")
mesh.from_pydata(p.tolist(), [], q.tolist())
mesh.update()
obj = bpy.data.objects.new("Master", mesh)
bpy.context.collection.objects.link(obj)
bpy.context.view_layer.objects.active = obj
obj.select_set(True)
mesh.uv_layers.new(name="Paint")
edges = {}
for row, corner in zip(q, ids):
    for i in range(4):
        a, b = row[i - 1], row[i]
        u, v = corner[i - 1], corner[i]
        key = (min(a, b), max(a, b))
        edges.setdefault(key, set()).add((u, v) if a < b else (v, u))
for e in mesh.edges:
    e.use_seam = len(edges[tuple(sorted(e.vertices))]) > 1
print("seams", sum(e.use_seam for e in mesh.edges), flush=True)
bpy.context.scene.tool_settings.use_uv_select_sync = True
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.0006)
bpy.ops.uv.average_islands_scale()
bpy.ops.object.mode_set(mode="OBJECT")
uv = mesh.uv_layers.active.data
coords = np.empty((len(uv), 2), np.float32)
uv.foreach_get("uv", coords.ravel())
# Preserve face and iris detail while equalizing density on the remainder.
coords[: 4 * nh] *= 2.8
coords.reshape(-1, 4, 2)[neck & (np.arange(len(q)) < nh)] /= 2.8
coords.reshape(-1, 4, 2)[neck] *= 1.4
coords[(nh + nb + 64) * 4 :] *= 1.7
coords.reshape(-1, 4, 2)[m["components"][q[:, 0]] >= 34] *= 2.2
uv.foreach_set("uv", coords.ravel())
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.uv.pack_islands(margin=0.0014, margin_method="FRACTION", shape_method="AABB")
bpy.ops.object.mode_set(mode="OBJECT")
uv = mesh.uv_layers.active.data
uv.foreach_get("uv", coords.ravel())
coords[:, 1] = 1 - coords[:, 1]
print(coords.min(0), coords.max(0))
np.save("local/quad_uv.npy", coords.reshape(-1, 4, 2))
audit = Path("skills/arcane-3d-modeling/scripts/arcane_mesh_audit.py")
if audit.is_file():
    import hashlib

    if (
        hashlib.sha256(audit.read_bytes()).hexdigest()
        == "cb84e6d2d09e70f8a265e738fb91861b55fc6c21a4faf3f2b86a109bf6d30996"
    ):
        runpy.run_path(str(audit), run_name="__main__")
