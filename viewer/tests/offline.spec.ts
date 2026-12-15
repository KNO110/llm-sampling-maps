import { test, expect, type Page } from "@playwright/test";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { mkdirSync, existsSync } from "node:fs";
const url = pathToFileURL(resolve("dist/index.html")).href;
const shots = resolve("../output/playwright");
mkdirSync(shots, { recursive: true });
test("the local comparison report opens the verified pair at each timing scope", async ({
  page,
}) => {
  const file = resolve("../out/collections/results.html");
  test.skip(!existsSync(file), "Optional private comparison report");
  await page.context().setOffline(true);
  await page.goto(pathToFileURL(file).href);
  await expect(page.locator("#points")).toHaveText("462,045,257,865,129,840");
  await expect(page.locator("#ratio")).toHaveText("6.46×");
  await page.getByRole("button", { name: "With setup and reload" }).click();
  await expect(page.locator("#ratio")).toHaveText("5.87×");
  await page.getByLabel("Model", { exact: true }).selectOption("Qwen4-35B-A3B");
  await expect(page.locator("#ratio")).toHaveText("3.56×");
  await page.getByLabel("Inspect depth").press("End");
  await expect(page.locator("#cursor")).toContainText("3,704");
  await page.locator("#family").selectOption("");
  await page.locator('[data-id="optledger"]').click();
  await expect(page.locator("#stops")).toContainText("20 at token limit");
  await page.getByRole("button", { name: "Build and save" }).click();
  await expect(page.locator("#ratio")).toHaveText("5.33×");
  for (const width of [1440, 1024, 820, 768, 390, 320]) {
    await page.setViewportSize({ width, height: 900 });
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(width);
  }
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.getByRole("link", { name: "Explore map" }).click();
  await page.getByLabel("Run metadata").click();
  await expect(page.getByLabel("Recorded comparison")).toContainText("334,767");
});
test("offline map collections switch files and compare compatible axes", async ({
  page,
}) => {
  const file = resolve("../out/collection.html");
  test.skip(!existsSync(file), "Export both ratio examples first");
  await page.context().setOffline(true);
  await page.goto(pathToFileURL(file).href);
  await expect(page.locator(".position")).toHaveText("1 of 2");
  await expect(page.locator(".filename span")).toHaveText("ratio-71.lsmap");
  await page.getByLabel("Run metadata").click();
  const profile = page.getByRole("region", { name: "Prefix profile" });
  await expect(profile).toBeVisible();
  await profile.getByLabel("Batch capacity").selectOption("1");
  await expect(profile.getByTestId("rounds")).toHaveText("41");
  await profile.getByLabel("Batch capacity").selectOption("64");
  await expect(profile.getByTestId("rounds")).toHaveText("16");
  await profile.getByLabel("Inspect prefix depth").press("End");
  await expect(profile.getByLabel("Inspect prefix depth")).toHaveAttribute(
    "aria-valuenow",
    "15",
  );
  await page.getByLabel("Close metadata").click();
  await page.getByLabel("Browse maps").click();
  await page.getByRole("button", { name: "Compare two" }).click();
  await page
    .locator("button.library-grid")
    .filter({ hasText: "ratio-42" })
    .click();
  await page.getByRole("button", { name: "Compare maps", exact: true }).click();
  await expect(page.locator(".versus")).toContainText("ratio-42.lsmap");
  await page.getByTitle("Next map").click();
  await expect(page.locator(".filename span")).toHaveText("ratio-42.lsmap");
  await expect(page.locator(".versus")).toHaveCount(0);
  await page.getByTitle("Previous map").click();
  await expect(page.locator(".position")).toHaveText("1 of 2");
  await page.getByLabel("Browse maps").click();
  const library = page.getByRole("dialog", { name: "Map library" });
  await expect(library).toBeVisible();
  await library.getByLabel("Map filter").selectOption("Same axes");
  await expect(library.locator(".library-row")).toHaveCount(2);
  await library.getByLabel("Find a map").fill("42");
  await expect(library.locator(".library-row")).toHaveCount(1);
  await library.getByRole("button", { name: "Compare two" }).click();
  await library.getByLabel("Find a map").fill("ratio-42");
  await library.locator("button.library-grid").click();
  await library
    .getByRole("button", { name: "Compare maps", exact: true })
    .click();
  await expect(page.locator(".versus")).toContainText("ratio-42.lsmap");
  await expect(page.getByLabel("Compare by")).toHaveValue("Token IDs");
  await page.getByLabel("Compare by").selectOption("Final text");
  await expect(page.locator(".legend")).toContainText("Same final text");
  await page.getByRole("button", { name: "2D", exact: true }).click();
  await page.getByLabel("Compare by").selectOption("Verdict");
  await expect(page.locator(".legend")).toContainText("Same verdict");
  await page.getByRole("button", { name: "1D", exact: true }).click();
  await expect(page.locator(".interval-scroll button").first()).toBeVisible();
  await page.setViewportSize({ width: 320, height: 680 });
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(320);
});
test("paired execution evidence preserves the two timing scopes", async ({
  page,
}) => {
  const file = resolve("../out/collections/he76-boundary.html");
  test.skip(!existsSync(file), "Optional local paired trial");
  await page.context().setOffline(true);
  await page.goto(pathToFileURL(file).href);
  await page.getByLabel("Run metadata").click();
  const comparison = page.getByRole("region", { name: "Recorded comparison" });
  await expect(comparison).toContainText("50,127");
  await expect(comparison.getByText("2.79×")).toBeVisible();
  await expect(comparison.getByText("2.66×")).toBeVisible();
  const dialog = page.getByRole("dialog", { name: "Map metadata" });
  await dialog.screenshot({ path: resolve(shots, "comparison.png") });
  await page.setViewportSize({ width: 375, height: 720 });
  expect(
    await dialog.evaluate((el) => el.scrollWidth - el.clientWidth),
  ).toBeLessThan(2);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.getByLabel("Close metadata").click();
  await page.getByTitle("Next map").click();
  await page.getByLabel("Run metadata").click();
  await expect(comparison).toHaveCount(0);
});
for (const [file, prefixes, build, cold] of [
  ["nanbeige-box38", "81,185", "6.46×", "5.87×"],
  ["qwen4-box76", "17,404", "5.33×", "3.56×"],
  ["ledger", "334,767", "5.33×", "5.25×"],
]) {
  test(`offline ${file} links a complete map to its measured control`, async ({
    page,
  }) => {
    const path = resolve(`../out/collections/${file}.html`);
    test.skip(!existsSync(path), "Optional local reasoning map");
    await page.context().setOffline(true);
    await page.goto(pathToFileURL(path).href);
    await page.getByLabel("Run metadata").click();
    const comparison = page.getByRole("region", {
      name: "Recorded comparison",
    });
    await expect(comparison).toContainText(prefixes);
    await expect(comparison.getByText(build, { exact: true })).toBeVisible();
    await expect(comparison.getByText(cold, { exact: true })).toBeVisible();
    const workload = page.getByLabel("Measured workload");
    await expect(workload).toContainText(
      file === "ledger" ? "20 at token limit" : "0 at token limit",
    );
    await expect(workload).toContainText("GiB peak GPU memory");
    await expect(page.getByLabel("Batch capacity")).toHaveValue(
      file === "nanbeige-box38" ? "64" : file === "ledger" ? "21" : "12",
    );
    await page.getByRole("dialog", { name: "Map metadata" }).screenshot({
      path: resolve(shots, `${file}-comparison.png`),
    });
    await page.getByLabel("Close metadata").click();
    await page.getByTitle("Next map").click();
    await page.getByLabel("Run metadata").click();
    await expect(comparison).toHaveCount(0);
  });
}
test("Qwen4 programming collection tracks partial coverage and seed-dependent grades", async ({
  page,
}) => {
  const file = resolve("../out/collections/12-qwen4-code.html");
  test.skip(!existsSync(file), "Optional local programming cohort");
  await page.context().setOffline(true);
  await page.goto(pathToFileURL(file).href);
  await page.getByLabel("Browse maps").click();
  const modal = page.getByRole("dialog", { name: "Map library" });
  await expect(modal.locator(".results-note")).not.toContainText("Reading", {
    timeout: 30000,
  });
  await modal.getByLabel("Map filter").selectOption("Partial");
  await expect(modal.locator(".library-row")).toHaveCount(1);
  await expect(modal.locator(".library-title strong")).toContainText(
    "he154-137",
  );
  await modal.getByLabel("Map filter").selectOption("Complete");
  await expect(modal.locator(".library-row")).toHaveCount(15);
  await modal.getByLabel("Find a map").fill("he96-71");
  await modal.locator(".library-row .library-grid").click();
  await expect(page.locator(".filename span")).toHaveText("he96-71.lsmap");
  await expect(page.locator(".badge").first()).toHaveText("fail");
  await page.getByLabel("Browse maps").click();
  await modal.getByLabel("Find a map").fill("he96-137");
  await modal.locator(".library-row .library-grid").click();
  await expect(page.locator(".filename span")).toHaveText("he96-137.lsmap");
  await expect(page.locator(".badge").first()).toHaveText("pass");
});
test("private research library supports study, coverage and length filters offline", async ({
  page,
}) => {
  const file = resolve("../out/collections/00-research.html");
  test.skip(!existsSync(file), "Optional local research data");
  await page.context().setOffline(true);
  await page.goto(pathToFileURL(file).href);
  await expect(page.locator(".filename small")).toHaveText("Joint change");
  await expect(
    page.getByRole("region", { name: "Boundary inspection" }),
  ).toBeVisible();
  await page.evaluate(() => document.fonts.ready);
  const answers = page.getByTitle("Show the full list of answers");
  const anchor = await answers.boundingBox();
  await page.getByLabel("Browse maps").click();
  const modal = page.getByRole("dialog", { name: "Map library" });
  await expect(modal.locator(".results-note")).not.toContainText("Reading", {
    timeout: 30000,
  });
  await page.screenshot({ path: resolve(shots, "library.png") });
  const search = modal.getByLabel("Find a map");
  await search.fill("qewn4 task:he154");
  await expect(modal.locator(".library-row").first()).toContainText("HE154");
  await modal.getByLabel("Filter by outcome").selectOption("Mixed verdicts");
  await expect(modal.locator(".results-note")).not.toContainText(
    "Checking outcomes",
    { timeout: 45000 },
  );
  await expect(modal.locator(".library-row").first()).toContainText("fail");
  await modal
    .getByRole("button", { name: "Clear filters", exact: true })
    .click();
  await modal.getByTitle("Arithmetic", { exact: true }).click();
  await modal.getByLabel("Map filter").selectOption("Complete");
  await modal.getByLabel("Sort maps").selectOption("Most answers");
  await expect(modal.locator(".results-note strong")).toHaveText("192");
  await modal.getByLabel("Find a map").fill("nanbeige 104729");
  await expect(modal.locator(".library-row")).toHaveCount(24);
  await page.setViewportSize({ width: 1280, height: 720 });
  expect(
    await modal.evaluate((e) => e.scrollWidth - e.clientWidth),
  ).toBeLessThanOrEqual(1);
  await modal.locator("button.library-grid").first().click();
  await expect(modal).toHaveCount(0);
  await expect(page.locator(".filename span")).toContainText("104729");
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.getByLabel("Browse maps").click();
  await modal
    .getByRole("button", { name: "Clear filters", exact: true })
    .click();
  await modal.getByLabel("Find a map").fill("answers:>=1000");
  await modal.locator("button.library-grid").first().click();
  await expect(answers.locator("b")).toHaveText(/\d,\d{3}/);
  expect(await answers.boundingBox()).toEqual(anchor);
});
test("large synthetic partition uses the full index in 3D and slice modes", async ({
  page,
}) => {
  const file = resolve("../out/stress.lsmap");
  test.skip(!existsSync(file), "Generate with tests/stress_map.py");
  await ready(page);
  await page.getByLabel("Select map file").setInputFiles(file);
  await expect(page.locator(".filename span")).toHaveText("stress.lsmap", {
    timeout: 30000,
  });
  await expect(page.locator(".response").first()).toHaveText("Sample 0");
  await expect(page.locator("footer")).toContainText("262,144 settings");
  await page.getByRole("button", { name: "2D", exact: true }).click();
  for (const [label, text] of [
    ["Temperature", "1.5"],
    ["Top-p", "1"],
    ["Min-p", "0.1"],
  ]) {
    const field = page.getByRole("textbox", { name: label });
    await field.fill(text);
    await field.press("Enter");
  }
  await expect(page.locator(".response").first()).toHaveText("Sample 3");
  await page.getByRole("button", { name: "1D", exact: true }).click();
  await expect(page.locator(".interval-scroll button")).toHaveCount(64);
  const rows = page.locator(".interval-scroll button");
  await rows.nth(8).click();
  const prev = page.getByTitle("Previous interval");
  const box = await prev.boundingBox();
  await page.getByTitle("Next interval").click();
  await expect(rows.nth(9)).toHaveAttribute("aria-current", "true");
  expect(await prev.boundingBox()).toEqual(box);
});
test("the exported file opens without network or library paths", async ({
  page,
}) => {
  const file = resolve("../out/demo.html");
  test.skip(
    !existsSync(file),
    "Run lsm export on the synthetic example first.",
  );
  await page.context().setOffline(true);
  await page.goto(pathToFileURL(file).href);
  await expect(page.getByText("Embedded map")).toBeVisible();
  await expect(page.locator("footer")).toContainText("270 settings");
  await expect(page.locator(".response").first()).not.toBeEmpty();
  await page.getByLabel("Map guide and shortcuts").click();
  const guide = page.getByRole("dialog", { name: "Map guide" });
  await expect(guide).toContainText("add another file");
  await expect(guide).not.toContainText("Jump to map number");
  await expect(guide).not.toContainText("Recorded examples");
});
async function ready(page: Page) {
  page.on("pageerror", (error) => console.error(error.message));
  page.on("console", (msg) => {
    if (msg.type() === "error") console.error(msg.text().slice(0, 320));
  });
  await page.context().setOffline(true);
  await page.goto(url);
  await page.getByText("Reading map…").waitFor({ state: "hidden" });
  await expect(page.getByRole("alert")).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "Inspector" })).toBeAttached();
}
test("standalone viewer opens the long HumanEval example offline", async ({
  page,
}) => {
  await ready(page);
  await expect(page.getByTestId("volume").locator("canvas")).toBeVisible();
  await expect(page.locator(".question")).toContainText("HumanEval/76");
  await expect(page.getByText("15.43%").first()).toBeVisible();
  await expect(page.getByText("72.13%").first()).toBeVisible();
  for (const [width, height] of [
    [1440, 900],
    [1280, 720],
    [1024, 768],
    [820, 1180],
    [768, 1024],
    [390, 844],
    [320, 640],
  ]) {
    await page.setViewportSize({ width, height });
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(170);
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(width);
    await page.screenshot({ path: resolve(shots, width + ".png") });
  }
});

test("exact point, camera, cut planes, slices, bounds and comparison", async ({
  page,
}) => {
  const external: string[] = [];
  page.on("request", (r) => {
    if (/^https?:/.test(r.url())) external.push(r.url());
  });
  await ready(page);
  await page
    .getByLabel("Select map file")
    .setInputFiles([
      resolve("../examples/ratio-71.lsmap"),
      resolve("../examples/ratio-42.lsmap"),
    ]);
  await expect(page.getByText("5.38%").first()).toBeVisible();
  await expect(page.getByText("8.52%").first()).toBeVisible();
  await expect(page.getByText("540", { exact: true }).first()).toBeVisible();
  await page.getByTitle("Pin answer for comparison").click();
  await page.getByRole("button", { name: /Verdict 8.52%/ }).click();
  await expect(page.locator(".response").first()).toHaveText("126");
  await expect(page.locator(".versus")).toContainText("First difference");
  await page.getByTitle("Unpin answer").click();
  await expect(page.locator(".badge").first()).toHaveText("pass");
  await page.getByText("Exact region bounds").click();
  await page.getByRole("button", { name: "Token IDs" }).click();
  await expect(page.locator(".response").first()).toContainText(" ");
  await page.getByTitle("Reset parameters and camera").click();
  await page.getByRole("textbox", { name: "Temperature" }).fill("2");
  await page.getByRole("textbox", { name: "Temperature" }).press("Enter");
  await expect(page.getByText("Outside the recorded values")).toBeVisible();
  await page.getByRole("textbox", { name: "Temperature" }).fill("0.8");
  await page.getByRole("textbox", { name: "Temperature" }).press("Enter");
  await page.getByLabel("Axis scale").selectOption("ordinal");
  await page.getByLabel("Projection").selectOption("perspective");
  await page.getByRole("button", { name: "Clip", exact: true }).first().click();
  await page.getByRole("button", { name: "Isolate" }).click();
  await page.getByRole("button", { name: "Show all" }).click();
  await page.getByTitle("Reset parameters and camera").click();
  await page.getByRole("button", { name: "2D", exact: true }).click();
  for (const a of ["0", "1", "2"]) {
    await page.getByLabel("Slice axis").selectOption(a);
    await page.locator("canvas.slice").click({ position: { x: 200, y: 150 } });
  }
  await page.screenshot({ path: resolve(shots, "slice.png") });
  await page.getByRole("button", { name: "1D", exact: true }).click();
  await page.getByLabel("Slice axis").selectOption("0");
  await page.locator(".interval-scroll button").first().click();
  await page.screenshot({ path: resolve(shots, "intervals.png") });
  await page.getByRole("button", { name: "3D", exact: true }).click();
  await page.getByLabel("Browse maps").click();
  await page.getByRole("button", { name: "Compare two" }).click();
  await page
    .locator("button.library-grid")
    .filter({ hasText: "ratio-42" })
    .click();
  await page.getByRole("button", { name: "Compare maps", exact: true }).click();
  await expect(page.locator(".versus")).toContainText("ratio-42.lsmap");
  await page.getByTitle("Remove comparison").click();
  const chooser = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Open map" }).click();
  await (await chooser).setFiles(resolve("../examples/ratio-42.lsmap"));
  await expect(page.locator(".filename span")).toHaveText("ratio-42.lsmap");
  await page.getByRole("textbox", { name: "Search answers" }).fill("126");
  await page.locator(".answers button").first().click();
  await expect(page.locator(".badge").first()).toHaveText("pass");
  await page.getByLabel("Select map file").setInputFiles({
    name: "broken.lsmap",
    mimeType: "application/octet-stream",
    buffer: Buffer.from("invalid"),
  });
  await expect(page.getByRole("alert")).toBeVisible();
  await expect(page.locator(".filename span")).toHaveText("ratio-42.lsmap");
  expect(external).toEqual([]);
});

test("software slice fallback without WebGL", async ({ page }) => {
  await page.addInitScript(() => {
    const original = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (
      this: HTMLCanvasElement,
      type: string,
      options: unknown,
    ) {
      if (type.startsWith("webgl")) return null;
      return original.call(this, type, options);
    } as typeof original;
  });
  await ready(page);
  await expect(page.locator("canvas.slice")).toBeVisible();
  await expect(
    page.getByRole("button", { name: "3D", exact: true }),
  ).toBeDisabled();
  await page.locator("canvas.slice").click();
  await expect(page.locator(".response").first()).toBeVisible();
});

test("greedy comparison includes zero and high temperature", async ({
  page,
}) => {
  const file = resolve("../out/temperatures.lsmap");
  test.skip(!existsSync(file), "Build the extended temperature example first");
  await ready(page);
  await page.getByLabel("Select map file").setInputFiles(file);
  await expect(page.locator(".filename span")).toHaveText("temperatures.lsmap");
  const temperature = page.getByRole("textbox", { name: "Temperature" });
  await expect(temperature).toHaveValue("0");
  await expect(
    page.getByRole("button", { name: /Token sequence/ }),
  ).toContainText("6.25%");
  await temperature.press("ArrowUp");
  await expect(temperature).toHaveValue("0.03125");
  await temperature.fill("4");
  await temperature.press("Enter");
  await expect(page.locator(".response").first()).toContainText(
    "Lisbon Lyon Athens Lyon",
  );
});

test("exact nearest token from an unfinished branch", async ({ page }) => {
  const file = resolve("../out/frontier.lsmap");
  test.skip(
    !existsSync(file),
    "Generate the partial map alongside the stress map",
  );
  await ready(page);
  await page.getByLabel("Select map file").setInputFiles(file);
  await expect(page.locator(".filename span")).toHaveText("frontier.lsmap");
  await expect(
    page.getByRole("button", { name: /Token sequence/ }),
  ).toContainText("25%");
  await expect(
    page.getByRole("button", { name: /Verdict/ }).first(),
  ).toContainText("Unknown");
  await page.getByText("Change coordinates").click();
  await expect(page.locator(".witness").first()).toContainText(
    "Prefix witness",
  );
  await expect(page.locator(".witness").first()).toContainText(
    "First difference at index 0",
  );
  await page.getByRole("button", { name: /Token sequence/ }).click();
  await expect(page.getByRole("textbox", { name: "Temperature" })).toHaveValue(
    "0.75",
  );
  await expect(
    page.getByRole("button", { name: /Token sequence/ }),
  ).toBeDisabled();
});

test("boundary magnification preserves the parent coordinates", async ({
  page,
}) => {
  await ready(page);
  const temperature = page.getByRole("textbox", { name: "Temperature" });
  const previous = await temperature.inputValue();
  await page.getByTitle("Inspect verdict boundary").click();
  const boundary = page.getByRole("region", { name: "Boundary inspection" });
  await expect(boundary).toContainText("Verdict change");
  await expect(page.locator("canvas.slice")).toBeVisible();
  await boundary.getByRole("button", { name: /B · Change/ }).click();
  await expect(page.locator(".badge").first()).toHaveText("fail");
  await boundary.getByRole("button", { name: /A · Reference/ }).click();
  await expect(temperature).toHaveValue(previous);
  await expect(page.locator(".badge").first()).toHaveText("pass");
  await page.getByTitle("Return to full slice").click();
  await expect(boundary).toHaveCount(0);
});

test("joint change on the long HumanEval map", async ({ page }) => {
  const file = resolve("../examples/joint-change.lsmap");
  await ready(page);
  await page.getByLabel("Select map file").setInputFiles(file);
  const boundary = page.getByRole("region", { name: "Boundary inspection" });
  await expect(boundary).toContainText("0.0449836%");
  await expect(boundary).toContainText("346");
  await expect(page.getByLabel("Slice axis")).toHaveValue("2");
  await expect(page.getByLabel("Color by")).toHaveValue("Correctness");
  await page.screenshot({ path: resolve(shots, "boundary.png") });
  const change = boundary.getByRole("button", { name: /B · Change/ });
  await change.click();
  await expect(page.locator(".badge").first()).toHaveText("fail");
  await page.getByRole("textbox", { name: "Temperature" }).press("ArrowUp");
  await expect(page.locator(".badge").first()).toHaveText("pass");
  await change.click();
  await page.getByRole("textbox", { name: "Top-p" }).press("ArrowDown");
  await expect(page.locator(".badge").first()).toHaveText("pass");
  for (const name of [/T only/, /Top-p only/]) {
    await boundary.getByRole("button", { name }).click();
    await expect(page.locator(".badge").first()).toHaveText("pass");
  }
  await page.locator("canvas.slice").click({ position: { x: 110, y: 43 } });
  await expect(page.locator(".badge").first()).toHaveText("fail");
  await page.getByLabel("Axis scale").selectOption("ordinal");
  await boundary.getByRole("button", { name: /A · Reference/ }).click();
  await expect(page.getByRole("textbox", { name: "Temperature" })).toHaveValue(
    "0.6",
  );
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: resolve(shots, "boundary-mobile.png") });
});

test("long maps separate token sequences and final answers", async ({
  page,
}) => {
  const file = resolve("../examples/schedule.lsmap");
  await ready(page);
  await page.getByLabel("Select map file").setInputFiles(file);
  await expect(page.locator(".filename span")).toHaveText("schedule.lsmap");
  await expect(page.locator(".thought-status")).toContainText("Active");
  await expect(
    page.getByRole("button", { name: /Final text/ }).first(),
  ).toBeVisible();
  await expect(page.getByRole("textbox", { name: "Temperature" })).toHaveValue(
    "0.6",
  );
  await page.getByTitle("Expand response").click();
  await expect(
    page.getByRole("dialog", { name: "Expanded response" }),
  ).toBeVisible();
  await page
    .getByRole("dialog")
    .getByRole("button", { name: "Token IDs" })
    .click();
  await page.getByLabel("Close response").click();
  await page.getByRole("button", { name: "Text", exact: true }).click();
  await page.getByLabel("Color by").selectOption("Thinking");
  await page.getByRole("textbox", { name: "Temperature" }).press("ArrowUp");
  await expect(
    page.getByRole("textbox", { name: "Temperature" }),
  ).not.toHaveValue("0.6");
  await page.getByLabel("Color by").selectOption("Answers");
  await page.screenshot({ path: resolve(shots, "long.png") });
});
