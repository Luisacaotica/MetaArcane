# License and provenance inventory · Phase 0

This is a development inventory, not clearance to distribute a build. The Phase 1 update below records the bundled derivatives. Verify the exact file and accompanying notices again before shipping. Record dependency wheels, native binaries and model terms separately.

## Candidates inspected

| Item | Evidence | Decision |
|---|---|---|
| ICT-FaceKit Light da5f95a607f5e6b37755b38d3385d7f2853732e5 | [MIT](https://github.com/USC-ICT/ICT-FaceKit/blob/da5f95a607f5e6b37755b38d3385d7f2853732e5/LICENSE), also present in [neutral OBJ](https://github.com/USC-ICT/ICT-FaceKit/blob/da5f95a607f5e6b37755b38d3385d7f2853732e5/FaceXModel/generic_neutral_mesh.obj). SHA-256 eedbc2576d8e5ea57f55255b8f98263213a1efb5431d8bfceed1d7aef10271f9 | Retain copyright and MIT notice with distributed copies or substantial derivatives. Verify each target file when importing. Excludes separate full models and scans. |
| MPFB 2.0.18 at 232321450cb8f1090efb30dd70465c6749dc94d6 | [base.obj](https://github.com/makehumancommunity/mpfb2/blob/232321450cb8f1090efb30dd70465c6749dc94d6/src/mpfb/data/3dobjs/base.obj) explicitly CC0, SHA-256 8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c. [Asset policy](https://static.makehumancommunity.org/about/license.html), [manifest](https://github.com/makehumancommunity/mpfb2/blob/232321450cb8f1090efb30dd70465c6749dc94d6/src/mpfb/blender_manifest.toml) | Core assets CC0. MPFB code GPL-3.0-or-later, MakeHuman source AGPL. No code copied. Check rig data, targets and community assets individually. |
| FLAME 2023 Open | [Official terms](https://flame.is.tuebingen.mpg.de/modellicense.html) and [release identification](https://flame.is.tuebingen.mpg.de/index.html) | Only flame2023_Open.pkl under CC BY 4.0 considered. Preserve authorship, license link and modification notice if adopted. Other variants excluded. |
| [nvdiffrast](https://github.com/NVlabs/nvdiffrast/blob/main/LICENSE.txt) and [nvdiffrec](https://github.com/NVlabs/nvdiffrec/blob/main/LICENSE.txt) | Section 3.3 of both upstream licenses restricts use | Excluded from development and shipping. |

## Current dependencies

Installed versions from importlib.metadata and package-lock.json. License families below are package-level. Audit bundled native components and retain actual notices before redistribution.

| Package | License or notice |
|---|---|
| Python 3.10 | PSF license and included notices |
| numpy 1.26.4, scipy 1.15.3 | BSD-3-Clause plus bundled native notices. SciPy is imported directly but currently installed transitively. |
| mediapipe 0.10.21 | Apache-2.0 package. Check model terms separately. |
| opencv-contrib-python 4.11.0.86 | Apache-2.0 upstream OpenCV, MIT packaging and additional wheel notices including codecs |
| pillow 11.3.0 | MIT-CMU and bundled codec notices |
| three 0.180.0 | MIT |
| lucide 0.468.0 | ISC with Feather MIT portions |
| gltf-validator 2.0.0-dev.3.10, playwright and playwright-core 1.66.0 | Apache-2.0 |
| absl-py 2.5.1, flatbuffers 26.12.11, jax and jaxlib 0.6.2, ml_dtypes 0.5.4, sentencepiece 0.2.3, tzdata 2026.6 | Apache-2.0 package metadata. Check bundled data and binaries. |
| attrs 26.1.0, fonttools 4.65.0, opt_einsum 3.4.0, pyparsing 3.3.4, six 1.17.0, sounddevice 0.5.6 | MIT. Check PortAudio binary notices. |
| cffi 2.1.1 | MIT-0 |
| contourpy 1.3.2, cycler 0.12.1, kiwisolver 1.5.1, protobuf 4.25.9, pycparser 3.11 | BSD family. Retain package-specific notices. |
| matplotlib 3.10.9 | Matplotlib license and included third-party terms |
| packaging 26.4, python-dateutil 3.0.0 | Apache-2.0 or BSD family under package terms |

## Assets, weights and tools

The legacy FaceMesh graph with refine_landmarks uses local wheel assets. The likely detector and refined landmark files are face_detection_short_range.tflite (SHA-256 bbff11cebd1eb27a1e004cae0b0e63ec8c551cbf34a4451148b4908b8db3eca8) and face_landmark_with_attention.tflite (e06a804e0144f9929eda782122916b35d60c697c3c9344013ca2bbe76a6ce2b4). The wheel also includes face_detection_full_range_sparse, face_landmark and iris_landmark. Resolve graph dependencies and model redistribution rights before packaging. No standalone Face Landmarker Tasks weight has been selected.

The legacy mesh, seeded paint, HTML mark and sample.csv are project-generated. No project-wide public license has been granted. Private reference art, test photos, comparison renders, user projects and captures stay local. No rights to redistribute reference art or train on it are assumed.

Developer tools include Git, gh, uv, Node/npm, Edge, Ruff and Prettier. They are not shipped. Blender, PyTorch, trimesh, libigl, xatlas, pygltflib, meshoptimizer, pytest, Hypothesis and SSIM tooling are evaluation candidates only. Record exact releases, component licenses and notices at adoption. Keep Blender as a separate executable for interchange tests and export.

## Fixed cage preview update

The Phase 1 preview ships assets/master.npz derived from the pinned ICT-FaceKit Light generic neutral and MIT expression files plus only the CC0 body group of HM08 above. The bake verifies the neutral and body digests and checks for the MIT grant in each included expression. No plugin code, community wardrobe, FLAME assets, reference photos or identity OBJ collection is bundled. Retain [the ICT MIT notice](assets/ICT-LICENSE.txt). Fixed exports embed the notice in asset.copyright. Retain it alongside converted exports if software strips metadata. All hair panel layouts and the generated face, underwear and hair brush textures are authored within this project.
