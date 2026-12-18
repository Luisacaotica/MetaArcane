"""Read-only PMX 2.x + XPS 2.15 / classic .mesh geometry inspection."""

import json
import struct
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "ref3dmodel"
OUT = ROOT / "local" / "inspection"


class Reader:
    def __init__(self, path):
        if (
            not path.resolve().is_relative_to(SRC.resolve())
            or path.stat().st_size > 64 * 1024**2
        ):
            raise ValueError("input path or size")
        self.stream = BytesIO(path.read_bytes())

    def take(self, n):
        if n < 0 or n > 64 * 1024**2:
            raise ValueError("invalid block size")
        b = self.stream.read(n)
        if len(b) != n:
            raise EOFError("truncated")
        return b

    def value(self, fmt="I"):
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))[0]

    def count(self, limit=1_000_000):
        n = self.value()
        if n > limit:
            raise ValueError(f"bad count {n} at {self.stream.tell()}")
        return n

    def shortstring(self):
        n = self.value("B")
        if n >= 128:
            n = n - 128 + 128 * self.value("B")
        return self.take(n).decode("utf-8", "replace")


def pmx(r):
    if (
        r.take(4) not in [b"PMX ", b"PMX\x10"]
        or not 2 <= r.value("f") < 2.2
        or r.value("B") not in (4, 8)
    ):
        raise ValueError("not PMX 2")
    enc, ext, vi, ti, _, bi, _, _ = r.take(8)
    if vi not in (1, 2, 4) or ti not in (1, 2, 4) or bi not in (1, 2, 4) or ext > 4:
        raise ValueError("unsupported PMX indices")

    def string():
        return r.take(r.count()).decode("utf-8" if enc else "utf-16le", "replace")

    for i in range(4):
        string()
    n = r.count()
    vertices = np.empty((n, 8), float)
    for row in vertices:
        row[:] = struct.unpack("<8f", r.take(32))
        r.take(16 * ext)
        kind = r.value("B")
        r.take([bi, 2 * bi + 4, 4 * bi + 16, 2 * bi + 40, 4 * bi + 16][kind] + 4)
    nf = r.count(6_000_000)
    f = np.frombuffer(r.take(vi * nf), dtype="<u" + str(vi)).reshape(-1, 3).astype("i")
    for _ in range(r.count(8192)):
        string()
    parts = []
    offset = 0
    for _ in range(r.count(4096)):
        title = string()
        string()
        r.take(65 + ti * 2 + 1)
        r.take(1 if r.value("B") else ti)
        string()
        size = r.count(6_000_000)
        if size % 3:
            raise ValueError("bad index group")
        parts.append((title, size // 3))
        offset += size
    if offset != nf:
        raise ValueError("material split")
    return vertices, f, parts, r.count(65536)


def xps(r):
    n = r.value()
    tangent = 16
    if n == 323232:
        major, minor = struct.unpack("<HH", r.take(4))
        if (major, minor) != (2, 15):
            raise ValueError("expected XPS 2.15")
        r.shortstring()
        skip = r.count()
        for _ in range(3):
            r.shortstring()
        r.take(skip * 4)
        n = r.count(65536)
        tangent = 0
    if n > 65536:
        raise ValueError("bone count")
    for _ in range(n):
        r.shortstring()
        r.take(14)
    verts = []
    tris = []
    parts = []
    offset = 0
    for _ in range(r.count(4096)):
        title = r.shortstring()
        uv_layers = r.count(16)
        for _ in range(r.count(128)):
            r.shortstring()
            r.take(4)
        size = r.count()
        if not uv_layers or size + offset > 1_000_000:
            raise ValueError("mesh bounds")
        stride = 28 + (8 + tangent) * uv_layers + (24 if n else 0)
        buf = r.take(size * stride)
        verts.append(
            np.column_stack(
                [
                    np.ndarray((size, 6), "<f", buf, 0, (stride, 4)),
                    np.ndarray((size, 2), "<f", buf, 28, (stride, 4)),
                ]
            )
        )
        faces = r.count(2_000_000)
        f = np.frombuffer(r.take(faces * 12), "<u4").reshape(-1, 3)
        if np.any(f >= size):
            raise ValueError("out of bounds")
        tris.append(f.astype("i") + offset)
        parts.append((title, faces))
        offset += size
    return np.vstack(verts), np.vstack(tris), parts, n


def files():
    return sorted(
        p
        for p in SRC.rglob("*")
        if p.suffix.lower() in {".mesh", ".pmx", ".xps"}
        and "nsfw" not in str(p).lower()
    )


def read(p):
    v, f, parts, bones = (pmx if p.suffix.lower() == ".pmx" else xps)(Reader(p))
    if (f < 0).any() or (f >= len(v)).any() or not np.isfinite(v).all():
        raise ValueError("invalid geometry")
    return v, f, parts, bones


def stats(v, f):
    pos = v[f, :3]
    uv = v[f, 6:]
    e = pos[:, 1:] - pos[:, :1]
    t = uv[:, 1:] - uv[:, :1]
    area = np.linalg.norm(np.cross(e[:, 0], e[:, 1]), axis=1)
    ua = np.abs(np.linalg.det(t))
    mask = (area > 1e-12) & (ua > 1e-12)
    # Singular value ratio of the inverse UV map measures directional stretching.
    j = np.linalg.solve(t[mask], e[mask])
    sv = np.linalg.svd(j, compute_uv=False)
    ratio = sv[:, 0] / sv[:, 1]
    return {
        "triangles": len(f),
        "vertices": len(np.unique(f)),
        "zero_uv": int((ua < 1e-12).sum()),
        "stretch_median_p95": np.percentile(ratio, [50, 95]).round(3).tolist()
        if len(ratio)
        else [],
    }


def obj(target, v, f, parts, flipped):
    with target.open("w", encoding="ascii") as stream:
        stream.write(
            "# Local geometry inspection only. Source units. No textures or skin.\n"
        )
        xyz = v[:, :3].copy()
        if flipped:
            xyz[:, 2] *= -1
        np.savetxt(stream, xyz, fmt="v %.8g %.8g %.8g")
        np.savetxt(stream, np.c_[v[:, 6], 1 - v[:, 7]], fmt="vt %.8g %.8g")
        offset = 0
        for i, (_, n) in enumerate(parts):
            stream.write(f"g material_{i:02d}\n")
            row = f[offset : offset + n] + 1
            if flipped:
                row = row[:, ::-1]
            stream.writelines(f"f {a}/{a} {b}/{b} {c}/{c}\n" for a, b, c in row)
            offset += n


def sheet(target, v, f, parts, selected, flipped):
    ids = np.repeat(np.arange(len(parts)), [n for _, n in parts])
    focus = np.isin(ids, selected)
    triangles = f[focus]
    p = v[:, :3].copy()
    if flipped:
        p[:, 2] *= -1
    panels = []
    N = 640
    for view in [0, 0.64, None]:
        img = np.full((N, N, 3), [37, 32, 31], np.uint8)
        if view is None:
            pts = np.int32(np.clip(v[:, 6:], -1, 2) * (N - 30) + 15)
            cv2.polylines(
                img, pts[f[ids == selected[0]]], True, (180, 173, 128), 1, cv2.LINE_AA
            )
        else:
            c, s = np.cos(view), np.sin(view)
            xyz = p @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            subset = xyz[np.unique(triangles)]
            pt = (xyz[:, :2] - (subset[:, :2].max(0) + subset[:, :2].min(0)) / 2) * (
                N * 0.9 / np.ptp(subset[:, :2], 0).max()
            )
            proj = np.int32(np.clip(pt * [1, -1] + N * 0.5, -8 * N, 8 * N))
            tri = xyz[triangles]
            a, b, d = tri.transpose(1, 0, 2)
            normal = np.cross(b - a, d - a)
            normal /= np.maximum(1e-10, np.linalg.norm(normal, axis=1)[:, None])
            normal[normal[:, 2] < 0] *= -1
            light = np.maximum(normal @ [-0.48, 0.61, 0.63], 0) * 0.7 + 0.3
            color = light[:, None] * np.array([206, 219, 228])
            if len(selected) > 1:
                color[ids[focus] == selected[-1]] *= 0.56
            for idx in np.argsort(tri[:, :, 2].mean(1)):
                poly = proj[triangles[idx]]
                cv2.fillConvexPoly(img, poly, color[idx].tolist(), cv2.LINE_AA)
                if not view:
                    cv2.polylines(img, [poly], True, [68, 59, 49], 1, cv2.LINE_AA)
        panels.append(img)
    cv2.imwrite(str(target), np.hstack(panels))


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    rows = []
    for i, path in enumerate(files()):
        v, f, parts, bones = read(path)
        stem = f"model_{i:02d}"
        flipped = path.suffix.lower() == ".pmx"
        print(stem, path.name, len(v), len(f))
        obj(OUT / (stem + ".obj"), v, f, parts, flipped)
        data = dict(
            id=stem, source=str(path.relative_to(SRC)), bones=bones, **stats(v, f)
        )
        data["parts"] = []
        offset = 0
        for name, n in parts:
            data["parts"].append(dict(name=name, **stats(v, f[offset : offset + n])))
            offset += n
        records.append(data)
        names = [p[0] for p in parts]
        if names[:5] == ["Body", "Face", "Teeth", "Eyes", "Hair"]:
            sheet(OUT / (stem + ".png"), v, f, parts, [1, 2, 3, 4], flipped)
            sheet(OUT / (stem + "_face.png"), v, f, parts, [1], flipped)
        elif "24_Assassin-Face_0.3_0_0" in names:
            ids = [names.index("24_Assassin-Face_0.3_0_0")]
            ids.extend(
                i for i, name in enumerate(names) if "+Assassin-Head-Basic-JP." in name
            )
            sheet(OUT / (stem + ".png"), v, f, parts, ids, flipped)
        elif "40_head_0.3_0_0" in names:
            ids = [
                names.index(k)
                for k in (
                    "40_head_0.3_0_0",
                    "40_eyes.L_0.8_0_0",
                    "40_eyes.R_0.8_0_0",
                    "41_hair_0.3_0_0",
                )
                if k in names
            ]
            sheet(OUT / (stem + ".png"), v, f, parts, ids, flipped)
        elif "face" in names:
            sheet(OUT / (stem + ".png"), v, f, parts, [names.index("face")], flipped)
        else:
            continue
        if path.name in ("Maddie.pmx", "xps.xps", "Aurora.pmx", "generic_item.mesh"):
            row = cv2.resize(
                cv2.imread(str(OUT / (stem + ".png"))),
                (840, 280),
                interpolation=cv2.INTER_AREA,
            )
            cv2.putText(
                row,
                stem,
                (6, 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
            )
            rows.append(row)
    if rows:
        cv2.imwrite(str(OUT / "summary.png"), np.vstack(rows))
    (OUT / "report.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    run()
