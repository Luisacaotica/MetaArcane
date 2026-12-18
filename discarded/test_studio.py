import json
import struct
import unittest
from pathlib import Path

import numpy as np

from character import build
from motion import read_clip
from server import fit

out = Path("local")
out.mkdir(exist_ok=True)


def inspect(data):
    magic, version, total, size = struct.unpack_from("<4sIII", data)
    assert magic == b"glTF" and version == 2 and total == len(data)
    doc = json.loads(data[20 : 20 + size])

    def array(i):
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        return np.frombuffer(
            data,
            {5126: "f", 5125: "I", 5123: "H"}[a["componentType"]],
            offset=28 + size + v["byteOffset"],
            count=a["count"]
            * {"VEC2": 2, "VEC3": 3, "VEC4": 4, "SCALAR": 1, "MAT4": 16}[a["type"]],
        ).reshape(a["count"], -1)

    return doc, array


class Studio(unittest.TestCase):
    def test_export(self):
        counts = []
        for lod in range(3):
            cfg = {"clip": Path("sample.csv").read_text()}
            data = build(cfg, lod)
            (out / f"Vera_LOD{lod}.glb").write_bytes(data)
            doc, a = inspect(data)
            import io

            from PIL import Image

            image = doc["bufferViews"][doc["images"][0]["bufferView"]]
            start = 28 + struct.unpack_from("<I", data, 12)[0] + image["byteOffset"]
            with Image.open(
                io.BytesIO(data[start : start + image["byteLength"]])
            ) as png:
                self.assertEqual(png.size, (1024, 1024))
                self.assertEqual(png.format, "PNG")
                png.verify()
            count = 0
            for mesh in doc["meshes"]:
                p = mesh["primitives"][0]
                idx = a(p["indices"])
                v = {k: a(i) for k, i in p["attributes"].items()}
                if mesh["name"] == "Face":
                    uv = v["TEXCOORD_0"]
                    self.assertEqual(len(uv), len(v["POSITION"]))
                    self.assertTrue((uv >= 0).all() and (uv <= 1).all())
                self.assertLess(idx.max(), len(v["POSITION"]))
                self.assertTrue(all(np.isfinite(x).all() for x in v.values()))
                np.testing.assert_allclose(v["WEIGHTS_0"].sum(1), 1, atol=1e-6)
                self.assertLess(v["JOINTS_0"].max(), len(doc["skins"][0]["joints"]))
                count += idx.size // 3
            face = doc["meshes"][0]
            names = face["extras"]["targetNames"]
            self.assertEqual(len(set(names)), 52)
            for name, t in zip(names, face["primitives"][0]["targets"], strict=True):
                delta = a(t["POSITION"])
                self.assertTrue(
                    np.isfinite(delta).all() and np.max(abs(delta)) > 1e-5, name
                )
            sampler = doc["animations"][0]["samplers"][0]
            np.testing.assert_allclose(
                a(sampler["output"]).reshape(-1, 52), read_clip(cfg["clip"], names)[1]
            )
            counts.append(count)
        print("Triangle counts", counts)
        self.assertTrue(counts[0] > counts[1] > counts[2])

    def test_extremes(self):
        for value in (0, 100):
            for cut in ["Bare", "Bob", "Long", "Sweep"]:
                cfg = dict.fromkeys(
                    "Height Waist Hips Shoulders Stylize Spacing Width Jaw Tilt Cheeks Openness Freckles Wrinkles Fullness".split()
                    + [
                        "Eye size",
                        "Nose length",
                        "Nose width",
                        "Mouth height",
                        "Lip width",
                    ],
                    value,
                )
                data = build(dict(cfg, cut=cut), 2)
                doc, a = inspect(data)
                for i in range(len(doc["accessors"])):
                    self.assertTrue(np.isfinite(a(i)).all())

    def test_invalid(self):
        for text in [
            "seconds,blah\n0,1",
            "time,jawOpen\n0,0\n0,1",
            "time,jawOpen\n0,0\n1,nan",
        ]:
            with self.assertRaises(ValueError):
                read_clip(text, ["jawOpen"])

    @unittest.skipUnless(Path("character test").is_dir(), "private portrait set absent")
    def test_portraits(self):
        import mediapipe as mp
        from PIL import Image

        for file in Path("character test").glob("*.jpg"):
            cfg = fit(file.read_bytes())
            with (
                Image.open(file) as im,
                mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True, refine_landmarks=True
                ) as m,
            ):
                lm = (
                    m.process(np.asarray(im.convert("RGB")))
                    .multi_face_landmarks[0]
                    .landmark
                )
                pts = np.array([(p.x * im.width, p.y * im.height) for p in lm])
            unit = np.linalg.norm(pts[152] - (pts[468] + pts[473]) / 2)
            source = np.array(
                [
                    np.linalg.norm(pts[i] - pts[j]) / unit
                    for i, j in [(468, 473), (61, 291), (33, 133), (362, 263)]
                ]
            )
            for style in [0, 76]:
                doc, a = inspect(build(dict(cfg, Stylize=style), 0))
                p = doc["meshes"][0]["primitives"][0]
                xyz = a(p["attributes"]["POSITION"])
                targets = dict(
                    zip(doc["meshes"][0]["extras"]["targetNames"], p["targets"])
                )
                spans = []
                for name in ["eyeSquintLeft", "eyeSquintRight", "mouthRollLower"]:
                    mask = np.linalg.norm(a(targets[name]["POSITION"]), axis=1) > 1e-6
                    if name == "mouthRollLower":
                        mask = (
                            np.abs(a(targets[name]["POSITION"])[:, 2] + 0.0038) < 1e-7
                        )
                    xx = xyz[mask, 0]
                    spans.append([xx.min(), xx.max()])
                measured = (
                    np.array(
                        [
                            np.mean(spans[0]) - np.mean(spans[1]),
                            *np.ptp(spans, axis=1)[[2, 0, 1]],
                        ]
                    )
                    / 0.109
                )
                print(
                    file.stem[:22],
                    style,
                    "projected relative error % [spacing, mouth, eyes]",
                    np.round(100 * (measured / source - 1), 1),
                )
                self.assertLess(abs(measured[0] / source[0] - 1), 0.05)
                if not style:
                    self.assertLess(abs(measured[2:] / source[2:] - 1).max(), 0.12)


if __name__ == "__main__":
    unittest.main()
