const { chromium } = require("playwright");
(async () => {
  const browser = await chromium.launch({
    channel: "msedge",
    args: ["--enable-unsafe-swiftshader"],
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1380, height: 750 },
    });
    page.on("console", (m) => {
      if (m.type() === "error") console.log(m.text().slice(0, 300));
    });
    page.on("pageerror", console.error);
    await page.goto(
      "http://127.0.0.1:" + (process.argv[2] || 8768) + "/overlay.html",
    );
    await page.waitForSelector("body[data-ready]", { timeout: 60000 });
    const shot = (name) =>
      page.locator("body").screenshot({ path: "local/hero/" + name + ".png" });
    await shot("overlay");
    await page.click("#fit");
    await shot("fitted");
    await page.check("#paint");
    await shot("paintfit");
    for (const value of [0, 100]) {
      await page.locator("#alpha").fill(String(value));
      await shot("layer" + value);
    }
    const model = page.waitForResponse((r) => r.url().endsWith("/model"));
    await page.click("nav a");
    const response = await model;
    if (
      !response.ok() ||
      response.request().postDataJSON()["Surface fit"] !== 100
    )
      throw Error("Studio did not request the fitted model");
    await page.waitForSelector('input[data-key="Surface fit"][value="100"]');
    await response.finished();
  } finally {
    await browser.close();
  }
})();
