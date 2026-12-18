"""Fixed mesh acceptance checks. Run from the project root."""

import unittest
from pathlib import Path

import numpy as np

from cage import FIT_PATH, DELTA, NAMES, REST, SHELL, F, Q, build, deform, rig
from test_studio import inspect


class FixedMesh(unittest.TestCase):
    def test_cage(self):
        skin = Q[:SHELL]
        self.assertEqual(skin.shape, (19854, 4))
        edges = np.vstack([skin[:, [j, (j + 1) % 4]] for j in range(4)])
        forward = edges[:, 0].astype("int64") * len(REST) + edges[:, 1]
        reverse = edges[:, 1].astype("int64") * len(REST) + edges[:, 0]
        np.testing.assert_array_equal(np.sort(forward), np.sort(reverse))
        self.assertEqual(len(forward), len(np.unique(forward)))
        presets = [{}, {"Stylize": 0}]
        if FIT_PATH.is_file():
            presets += [dict(cfg, **{"Surface fit": 100}) for cfg in presets]
        for cfg in presets:
            p, Y = deform(cfg)
            self.assertTrue(np.isfinite(p).all())

            def normals(pts):
                v = pts[F]
                return np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])

            n = normals(p)
            self.assertTrue((np.linalg.norm(n, axis=1) > 0).all())
            self.assertTrue(((n * normals(REST)).sum(1) > 0).all())
            self.assertTrue(((n[: len(Q)] * n[len(Q) :]).sum(1) > 0).all())
            bones, (ids, w) = rig(p, Y)
            self.assertLess(ids.max(), len(bones))
            np.testing.assert_allclose(w.sum(1), 1)
            self.assertTrue((w >= 0).all())
        print(
            "Closed skin shell,",
            len(skin),
            "quads. No zero-area or reversed triangles on all tested presets.",
        )

    def test_atlas(self):
        from cage import CORNERS, LOOKUP, UV, TF

        np.testing.assert_array_equal(LOOKUP[CORNERS], Q)
        np.testing.assert_array_equal(LOOKUP[TF], F)
        a, b, c = UV[TF].transpose(1, 0, 2)
        self.assertTrue((np.cross(b - a, c - a) < 0).all())
        self.assertAlmostEqual(deform({})[1], 155.9)

    def test_export(self):
        data = build({"cut": "Bob", "clip": Path("sample.csv").read_text()})
        Path("local/Fixed.glb").write_bytes(data)
        doc, a = inspect(data)
        self.assertEqual(len(doc["skins"][0]["joints"]), 17)
        self.assertEqual(len(doc["animations"]), 1)
        self.assertEqual(len(set(NAMES)), 52)
        self.assertTrue(np.all(np.abs(DELTA).max(axis=(1, 2)) > 0))
        self.assertEqual(DELTA.shape[1:], REST.shape)
        self.assertEqual(doc["materials"][-1]["alphaMode"], "MASK")
        self.assertEqual(len(doc["images"]), 4)
        self.assertEqual(doc["meshes"][0]["extras"]["targetNames"], NAMES)
        brows = doc["meshes"][1]
        self.assertEqual(brows["name"], "Brows")
        self.assertEqual(brows["extras"]["targetNames"], NAMES)
        channels = doc["animations"][0]["channels"]
        self.assertEqual(
            [doc["nodes"][ch["target"]["node"]]["name"] for ch in channels],
            ["Face", "Brows"],
        )
        for key in ["browInnerUp", "browOuterUpLeft", "browOuterUpRight"]:
            delta = a(brows["primitives"][0]["targets"][NAMES.index(key)]["POSITION"])
            self.assertGreater(abs(delta).max(), 0.0001)
        # The raised lash strips must follow their own eyelid through the
        # exported track. Separate sides must also support a one-eye wink.
        detail = brows["primitives"][0]
        pos = a(detail["attributes"]["POSITION"])
        triangles = a(detail["indices"]).reshape(-1, 3)
        for sign, side in [(1, "Left"), (-1, "Right")]:
            delta = a(detail["targets"][NAMES.index("eyeBlink" + side)]["POSITION"])
            moving = pos[:, 0] * sign > 0
            self.assertGreater(-delta[moving, 1].min(), 0.008)
            self.assertLess(np.abs(delta[~moving, 1]).max(), 0.001)
            for t in np.linspace(0, 1, 5):
                va, vb, vc = (pos + t * delta)[triangles].transpose(1, 0, 2)
                self.assertGreater(
                    np.linalg.norm(np.cross(vb - va, vc - va), axis=1).min(), 1e-10
                )
        # Check the actual exported profile. Area checks alone missed a
        # reversal between the lower lip and the chin during jaw travel.
        from cage import LOOKUP

        prim = doc["meshes"][0]["primitives"][0]
        rest = a(prim["attributes"]["POSITION"])

        def motion(name):
            return a(prim["targets"][NAMES.index(name)]["POSITION"])

        x, y, z = REST[LOOKUP].T
        samples = np.where((abs(x) < 0.15) & (y < -8.5) & (y > -11.3) & (z > 9.3))[0]
        samples = samples[np.argsort(-y[samples])]
        self.assertGreaterEqual(len(samples), 4)
        for t in np.linspace(0, 1, 11):
            posed = rest + t * motion("jawOpen")
            self.assertTrue((np.diff(posed[samples, 1]) <= 0).all())
            self.assertGreater(posed[samples[0], 1] - posed[samples[-1], 1], 0.014)
        self.assertLess(abs(motion("mouthClose")).max(), 0.001)
        self.assertLess(abs(motion("tongueOut")[z > 8.4]).max(), 1e-6)
        for mesh in doc["meshes"]:
            prim = mesh["primitives"][0]
            v = {k: a(i) for k, i in prim["attributes"].items()}
            self.assertTrue(np.isfinite(v["POSITION"]).all())
            self.assertTrue(
                (v["TEXCOORD_0"] >= 0).all() and (v["TEXCOORD_0"] <= 1).all()
            )
            np.testing.assert_allclose(v["WEIGHTS_0"].sum(1), 1, atol=1e-6)
        _, names = inspect(build({"Width": 68, "Jaw": 40, "Stylize": 24}))
        k = doc["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"]
        np.testing.assert_array_equal(a(k), names(k))
        print(
            "GLB with 52 targets, 17 bones, identical UVs and four embedded textures."
        )


if __name__ == "__main__":
    unittest.main()
