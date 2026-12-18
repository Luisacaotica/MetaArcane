# Local reference inspection

Run `.venv\Scripts\python inspection/reference.py` from the project root with NumPy and OpenCV installed. The script scans `ref3dmodel/` for PMX 2.x, classic binary XNALara mesh and XPS 2.15 files up to 64 MiB, skipping paths containing `nsfw`. This is a filename filter only. Review new input files before running. FBX and ASCII files are outside its scope.

All derived files remain in `local/inspection/`. Keep these private and separate from app assets. Model numbers follow sorted paths and can change between runs. Use the current `report.json` to map IDs to sources. Prior outputs are retained when a file disappears.

* OBJ files contain positions in source units, first-layer UVs and numbered material groups. PMX depth and winding are reversed, and V is flipped for OBJ. Alternate outfits may occupy the same space. Hide unwanted groups before inspecting a mesh. Texture paths are never opened. Rig, weights, expressions and physics are omitted.
* For recognised head materials, PNG columns show frontal wire, three-quarter flat shading and the face material's UVs. The contact sheet `summary.png` compares four examples. Sorting triangles by mean depth can leave small occlusion artifacts.
* The report records bone counts, triangle and referenced vertex counts, collapsed UV triangles and median/95th percentile directional stretch. Each valid triangle contributes one ratio of largest to smallest singular values of its UV-to-position map. A value of 1 indicates equal scaling in both directions. This assumes a square texture. Degenerate UVs and geometry are excluded from percentiles. Check seam continuity, overlaps, density and posed deformation separately.

In the initial sample the stylized bob uses 818 hair triangles and 1,462 face triangles. Compare the spacing around the lids and lips against the long cheek edges. A second stylized face has 5,618 triangles with p95 stretch 1.565 and no collapsed UVs. The denser realistic head includes the neck and shoulders, so total triangle counts alone are a poor quality target. These are triangulated exports. Their original quad layouts cannot be inferred reliably.

## Meshy head comparison

Run python inspection/meshy.py for the local quantized reference inventory, then python -m unittest test_cage and node qa/hero.cjs local/Fixed.glb local/hero. The top row shows face_aproximation.glb, the bottom shows the fixed head. Orthographic views center the eyes and use approximate crown-to-eye scaling. The wire views show exported triangles above and source quad edges below. The Meshy expression and estimated pupils are reference cues only. The scripts require the private Betterapproach inputs and keep the results under local/.
