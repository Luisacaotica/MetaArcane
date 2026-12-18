"""Transfer procedural paint to the fixed quad atlas at texel centers."""

from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np

with np.load(Path(__file__).parent / "assets/unwrap.npz") as data:
    LOOKUP, UV, CORNERS = data["lookup"], data["uv"], data["corners"]

SIZE = 3072


@lru_cache(1)
def raster(source, indices):
    src = np.frombuffer(source, "f").reshape(-1, 2) * [2048, 1024] - 0.5
    faces = np.frombuffer(indices, "i").reshape(-1, 3)
    xy = UV * SIZE - 0.5
    target = np.full((SIZE, SIZE, 2), -1, np.float32)
    for f in np.array_split(faces, 256):
        pts = xy[f]
        lo = np.ceil(pts.min(1)).astype(int)
        wh = np.maximum(0, np.floor(pts.max(1)).astype(int) - lo + 1)
        count = wh.prod(1)
        i = np.repeat(np.arange(len(f)), count)
        k = np.arange(len(i)) - (count.cumsum() - count)[i]
        x = lo[i, 0] + k % wh[i, 0]
        y = lo[i, 1] + k // wh[i, 0]
        a, b, c = pts.transpose(1, 0, 2)
        bx, by = (b - a).T
        cx, cy = (c - a).T
        dx, dy = x - a[i, 0], y - a[i, 1]
        det = (bx * cy - by * cx)[i]
        s = (dx * cy[i] - dy * cx[i]) / det
        t = (dy * bx[i] - dx * by[i]) / det
        ok = (s >= 0) & (t >= 0) & (s + t <= 1)
        u, v, w = src[f[i[ok]]].transpose(1, 0, 2)
        target[y[ok], x[ok]] = u + (v - u) * s[ok, None] + (w - u) * t[ok, None]
    # Extend each island into its gutter to protect against mip bleed.
    mask = (target[:, :, 0] < 0).astype("uint8")
    dist, labels = cv2.distanceTransformWithLabels(
        mask, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    pad = (mask > 0) & (dist < 6)
    target[pad] = target[mask == 0][labels[pad] - 1]
    return cv2.convertMaps(target, None, cv2.CV_16SC2)


@lru_cache(3)
def bake(png, source, indices):
    maps = raster(source, indices)
    image = cv2.imdecode(np.frombuffer(png, "uint8"), cv2.IMREAD_COLOR)
    out = cv2.remap(image, *maps, cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    return cv2.imencode(".png", out, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()
