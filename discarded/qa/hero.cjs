// Offline GLB rendering in a clean process. Request routing never opens a port.
const fs = require("node:fs"),
  path = require("node:path"),
  { chromium } = require("playwright");
(async () => {
  const [file, folder = "local/qa"] = process.argv.slice(2);
  if (!file)
    throw Error("Usage: node qa/closeups.cjs local/Fixed.glb local/qa");
  fs.mkdirSync(folder, { recursive: true });
  const root = path.resolve("node_modules/three");
  const browser = await chromium.launch({
    channel: "msedge",
    args: ["--enable-unsafe-swiftshader"],
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1680, height: 560 },
    });
    page.on("pageerror", (e) => console.error(e));
    await page.route("**/*", async (route) => {
      const request = new URL(route.request().url());
      if (request.origin !== "http://audit.test") return route.abort();
      if (request.pathname === "/")
        return route.fulfill({
          contentType: "text/html",
          body: '<body style="margin:0"><script type=importmap>{"imports":{"three":"/build/three.module.js"}}</script></body>',
        });
      if (request.pathname === "/reference.glb")
        return route.fulfill({
          path: "ref3dmodel/Betterapproach/face_aproximation.glb",
          contentType: "model/gltf-binary",
        });
      if (request.pathname === "/character.glb")
        return route.fulfill({ path: file, contentType: "model/gltf-binary" });
      const item = path.resolve(root, "." + request.pathname);
      if (!item.startsWith(root + path.sep) || !item.endsWith(".js"))
        return route.abort();
      return route.fulfill({
        path: item,
        contentType: "application/javascript",
      });
    });
    await page.goto("http://audit.test/");

    await page.evaluate(async () => {
      const T = await import("three"),
        { GLTFLoader } = await import("/examples/jsm/loaders/GLTFLoader.js");
      const renderer = new T.WebGLRenderer({
        antialias: true,
        preserveDrawingBuffer: true,
      });
      renderer.setSize(280, 280);
      const board = document.createElement("canvas");
      board.width = 1680;
      board.height = 560;
      document.body.appendChild(board);
      const ctx = board.getContext("2d");
      for (const [row, url] of ["reference", "character"].entries()) {
        const gltf = await new GLTFLoader().loadAsync("/" + url + ".glb");
        const scene = new T.Scene(),
          model = gltf.scene;
        scene.add(model, new T.HemisphereLight(0xffffff, 0xbab3af, 1.25));
        const key = new T.DirectionalLight(0xfff7ee, 2.2);
        key.position.set(-3, 5, 4);
        scene.add(key);
        const face = row
          ? model.getObjectByName("Face")
          : model.getObjectByProperty("isMesh", true);
        model.traverse((o) => {
          if (o.isMesh && row && o !== face && o.name !== "Brows")
            o.visible = false;
        });
        model.updateMatrixWorld(true);
        const geo = face.geometry;
        const clay = new T.MeshStandardMaterial({
          color: 0xbfc4cb,
          roughness: 1,
        });
        const dark = new T.MeshBasicMaterial({ color: 0 });
        const wire = new T.WireframeGeometry(geo);
        if (row) {
          const ix = geo.index.array,
            edges = [];
          for (let i = 0; i < ix.length / 2; i += 3) {
            let a = ix[i],
              b = ix[i + 1],
              c = ix[i + 2],
              d = ix[i + ix.length / 2 + 2];
            edges.push(a, b, b, c, c, d, d, a);
          }
          wire.setAttribute("position", geo.attributes.position);
          wire.setIndex(edges);
        }
        const lines = new T.LineSegments(
          wire,
          new T.LineBasicMaterial({
            color: 0x161c23,
            transparent: true,
            opacity: 0.55,
          }),
        );
        face.add(lines);
        const center = new T.Vector3(0, row ? 1.559 : 0.0133, 0);
        const h = row ? 0.132 : 0.59;
        for (const [col, angle] of [0, 42, 90, 42, 0, 90].entries()) {
          const a = (angle * Math.PI) / 180;
          const camera = new T.OrthographicCamera(-h, h, h, -h, 0.01, 10);
          camera.position
            .copy(center)
            .add(new T.Vector3(3 * Math.sin(a), 0, 3 * Math.cos(a)));
          camera.lookAt(center);
          face.material = col >= 4 ? dark : clay;
          const brows = model.getObjectByName("Brows");
          if (brows) brows.material = face.material;
          lines.visible = col === 3;
          renderer.setClearColor(col >= 4 ? 0xffffff : 0x343943);
          renderer.render(scene, camera);
          ctx.drawImage(renderer.domElement, 280 * col, 280 * row);
        }
      }
    });
    await page.screenshot({ path: path.join(folder, "hero.png") });
  } finally {
    await browser.close();
  }
})();
