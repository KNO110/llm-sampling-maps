import { test, expect, type Page } from "@playwright/test";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { readFile } from "node:fs/promises";

const maps = (...names: string[]) =>
  names.map((n) => resolve("../examples/" + n + ".lsmap"));

async function navigationLayout(page: Page) {
  await page.evaluate(() => document.fonts.ready);
  return page
    .locator(
      ".topbar .brand, .filename svg, .library-trigger, .map-stepper .icon, .map-counter, .actions button, .coordinate .step-field, .inspector .inline-action",
    )
    .evaluateAll((elements) =>
      elements.map((el) => {
        const { x, y, width, height } = el.getBoundingClientRect();
        return [x, y, width, height];
      }),
    );
}

async function jump(page: Page, number: string) {
  await page.keyboard.press("g");
  const field = page.getByRole("textbox", { name: "Map number" });
  await expect(field).toBeFocused();
  await field.fill(number);
  await field.press("Enter");
}
test.beforeEach(async ({ page }) => {
  await page.context().setOffline(true);
  await page.goto(pathToFileURL(resolve("dist/index.html")).href);
  await expect(page.locator(".filename span")).toHaveText("power.lsmap");
});

test("retain color, viewpoint and answer filters across maps and comparison", async ({
  page,
}) => {
  const color = page.getByLabel("Color by");
  const temperature = page.getByRole("textbox", { name: "Temperature" });
  await page
    .getByLabel("Select map file")
    .setInputFiles(maps("ratio-71", "ratio-42", "power"));
  await expect(page.locator(".position")).toHaveText("1 of 3");
  await color.selectOption("Correctness");
  await page.getByRole("button", { name: "2D", exact: true }).click();
  await temperature.fill("0.8");
  await temperature.press("Enter");
  await page
    .getByLabel("Filter answers by verdict")
    .getByRole("button", { name: /Pass/ })
    .click();
  await page.getByTitle("Next map").click();
  await expect(page.locator(".filename span")).toHaveText("ratio-42.lsmap");
  await expect(color).toHaveValue("Correctness");
  await expect(temperature).toHaveValue("0.8");
  await expect(
    page
      .getByLabel("Filter answers by verdict")
      .getByRole("button", { name: /Pass/ }),
  ).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator("canvas.slice")).toBeVisible();
  await page.getByLabel("Browse maps").click();
  await page.getByRole("button", { name: "Compare two" }).click();
  await page
    .locator("button.library-grid")
    .filter({ hasText: "ratio-71" })
    .click();
  await page.getByRole("button", { name: "Compare maps", exact: true }).click();
  await expect(color).toHaveValue("Comparison");
  await page.getByLabel("Compare by").selectOption("Verdict");
  await page.getByTitle("Remove comparison").click();
  await expect(color).toHaveValue("Correctness");
  await page.getByTitle("Next map").click();
  await expect(page.locator(".filename span")).toHaveText("power.lsmap");
  await expect(temperature).toHaveValue("0.6");
  await expect(color).toHaveValue("Correctness");
  await color.selectOption("Thinking");
  await page.getByTitle("Previous map").click();
  await expect(color).toHaveValue("Answers");
  await page.getByTitle("Next map").click();
  await expect(color).toHaveValue("Thinking");
});

test("the library keeps its search and sort, and navigation follows those results", async ({
  page,
}) => {
  await page
    .getByLabel("Select map file")
    .setInputFiles(maps("ratio-71", "power", "ratio-42", "ledger"));
  await expect(page.locator(".position")).toHaveText("1 of 4");
  await page.getByLabel("Browse maps").click();
  const search = page.getByLabel("Find a map");
  await search.fill("ratio");
  await page.getByLabel("Sort maps").selectOption("Name");
  await expect(page.locator(".library-row")).toHaveCount(2);
  await search.press("Enter");
  await expect(page.locator(".filename span")).toHaveText("ratio-42.lsmap");
  await page.getByTitle("Next map").click();
  await expect(page.locator(".filename span")).toHaveText("ratio-71.lsmap");
  await page.getByLabel("Browse maps").click();
  await expect(search).toHaveValue("ratio");
  await expect(page.getByLabel("Sort maps")).toHaveValue("Name");
  await page
    .getByRole("button", { name: "Clear filters", exact: true })
    .click();
  await expect(page.locator(".library-row")).toHaveCount(4);
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toHaveCount(0);
});

test("the navigation controls stay fixed as names, digit counts and run details change", async ({
  page,
}) => {
  test.setTimeout(120000);
  const good = await readFile(maps("primes-71")[0]);
  const other = await readFile(maps("power-fast")[0]);
  const files = Array.from({ length: 101 }, (_, i) => ({
    name:
      (i % 2 ? "Throughput trials · " + "long-name-".repeat(12) : "Test · ") +
      (i + 1) +
      ".lsmap",
    mimeType: "application/octet-stream",
    buffer: i % 2 ? other : good,
  }));
  await page.getByLabel("Select map file").setInputFiles(files);
  const position = page.locator(".position");
  await expect(position).toHaveText("1 of 101");
  const next = page.getByTitle("Next map", { exact: true });
  for (const [width, height] of [
    [1440, 900],
    [1024, 768],
  ]) {
    await page.setViewportSize({ width, height });
    const layout = await navigationLayout(page);
    for (const n of [9, 99]) {
      await jump(page, String(n));
      await expect(position).toHaveText(n + " of 101");
      expect(await navigationLayout(page)).toEqual(layout);
      const rect = (await next.boundingBox())!;
      const x = rect.x + rect.width / 2,
        y = rect.y + rect.height / 2;
      await page.mouse.click(x, y);
      await expect(position).toHaveText(n + 1 + " of 101");
      expect(await navigationLayout(page)).toEqual(layout);
      await expect(page.locator(".filename span")).toContainText("long-name-");
      for (const selector of [".model .tags span", ".topbar", ".model .tags"]) {
        expect(
          await page
            .locator(selector)
            .evaluateAll((els) =>
              els.every((el) => el.scrollWidth <= el.clientWidth + 1),
            ),
        ).toBe(true);
      }
      await page.mouse.click(x, y);
      await expect(position).toHaveText(n + 2 + " of 101");
    }
  }
  await expect(next).toBeDisabled();
});

test("number entry follows search results and validates the requested position", async ({
  page,
}) => {
  await page.keyboard.press("l");
  const search = page.getByLabel("Find a map");
  await search.fill("task:he76");
  await expect(page.locator("button.library-grid")).toHaveCount(2);
  await search.press("Enter");
  const position = page.locator(".position");
  await expect(position).toHaveText("1 of 2");
  const layout = await navigationLayout(page);
  await position.click();
  const input = page.getByLabel("Map number", { exact: true });
  await expect(input).toHaveValue("1");
  expect(await navigationLayout(page)).toEqual(layout);
  for (const invalid of ["0", "3", "1.5", "1,0", ""]) {
    await input.fill(invalid);
    await input.press("Enter");
    await expect(input).toHaveAttribute("aria-invalid", "true");
    await expect(page.getByRole("alert")).toContainText("1 to 2");
    await expect(page.locator(".filename span")).toHaveText("power.lsmap");
  }
  await input.press("Escape");
  await expect(position).toHaveText("1 of 2");
  await jump(page, "2");
  await expect(page.locator(".filename span")).toHaveText("power-fast.lsmap");
  await expect(position).toHaveText("2 of 2");
  await page.getByTitle("Reset library filters").click();
  await expect(position).toHaveText("2 of 12");
  expect(await navigationLayout(page)).toEqual(layout);
});

test("recent maps stay in navigation order as each one is opened", async ({
  page,
}) => {
  const next = page.getByTitle("Next map", { exact: true });
  const name = page.locator(".filename span");
  await next.click();
  await expect(name).toHaveText("power-fast.lsmap");
  await next.click();
  await expect(name).toHaveText("joint-change.lsmap");
  await page.getByLabel("Browse maps").click();
  await page.getByTitle("Recent", { exact: true }).click();
  await expect(page.locator("button.library-grid")).toHaveCount(3);
  await page.locator("button.library-grid").first().click();
  await expect(page.locator(".position")).toHaveText("1 of 3");
  await next.click();
  await expect(page.locator(".position")).toHaveText("2 of 3");
  await expect(name).toHaveText("power-fast.lsmap");
  await next.click();
  await expect(page.locator(".position")).toHaveText("3 of 3");
  await expect(name).toHaveText("power.lsmap");
  await page.getByTitle("Previous map", { exact: true }).click();
  await expect(name).toHaveText("power-fast.lsmap");
});

test("key navigation, resizable inspector and precise controls", async ({
  page,
}) => {
  await page.getByLabel("Select map file").setInputFiles(maps("ratio-71"));
  await expect(page.locator(".filename span")).toHaveText("ratio-71.lsmap");
  const t = page.getByRole("textbox", { name: "Temperature" });
  await page.keyboard.press("v");
  await expect(page.getByLabel("Color by")).toHaveValue("Correctness");
  await page.getByLabel("Increase Temperature").click();
  await expect(t).not.toHaveValue("1");
  await page.keyboard.press("Alt+ArrowLeft");
  await expect(t).toHaveValue("1");
  await page.getByTitle("Next point (Alt + Right)").click();
  await expect(t).not.toHaveValue("1");
  await t.fill("0,8");
  await t.press("Enter");
  await expect(t).toHaveValue("0.8");
  await page.getByTitle("Previous point (Alt + Left)").click();
  await expect(t).not.toHaveValue("0.8");
  const split = page.getByRole("separator", { name: "Inspector width" });
  const before = Number(await split.getAttribute("aria-valuenow"));
  await split.press("ArrowLeft");
  await expect(split).toHaveAttribute("aria-valuenow", String(before + 24));
  await split.press("Enter");
  await expect(split).toHaveAttribute("aria-valuenow", String(before));
  await page.keyboard.press("/");
  await expect(page.getByLabel("Search answers")).toBeFocused();
  await page.getByLabel("Search answers").fill("126");
  await page.getByLabel("Search answers").press("Enter");
  await expect(page.locator(".response").first()).toHaveText("126");
});

test("the grid example compares graded programs and both token differences", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1280, height: 720 });
  await page.getByRole("button", { name: "Examples", exact: true }).click();
  await expect(page.locator(".example-bars button")).toHaveCount(12);
  await expect(page.locator(".example-key")).toContainText("Model answer");
  await page.getByRole("button", { name: "Compare the programs" }).click();
  await expect(page.locator(".badge").first()).toHaveText("fail");
  await expect(page.locator(".measured-legend")).toContainText("8.04%");
  await page.getByTitle("Expand response").click();
  const d = page.getByRole("dialog", { name: "Expanded response" });
  await expect(d.locator("article")).toHaveCount(2);
  await d.getByText("Full output").click();
  await d.getByText("Jump to first text difference").click();
  await expect(d.locator("pre .diff").first()).toBeInViewport();
  await d.getByText("Token IDs").click();
  await expect(d.locator("pre .diff").last()).toBeInViewport();
  await expect(d).toContainText("1421");
  await page.keyboard.press("Escape");
  await expect(d).toHaveCount(0);
  await expect(page.getByLabel("Boundary inspection")).toBeVisible();
});

test("all built-in studies can open offline, including comparisons and timings", async ({
  page,
}) => {
  test.setTimeout(120000);
  for (const [index, name] of [
    "power",
    "joint-change",
    "rotation",
    "schedule",
    "primes-71",
    "ledger",
    "decode-fast",
    "ratio-71",
  ].entries()) {
    await page.getByRole("button", { name: "Examples", exact: true }).click();
    const modal = page.getByRole("dialog", { name: "Recorded examples" });
    await modal.locator("nav button").nth(index).click();
    if (index === 3) {
      const grid = modal.getByLabel("Answer grades by setting");
      await expect(grid.getByRole("button")).toHaveCount(27);
      const tiles = grid.locator("button i");
      await expect(tiles).toHaveCount(54);
      expect(
        await tiles.evaluateAll((elements) =>
          elements.every(
            (tile) => tile.clientWidth >= 8 && tile.clientHeight >= 16,
          ),
        ),
      ).toBe(true);
      await expect(
        grid.getByRole("button", { name: /On Pass · Off Fail/ }),
      ).toHaveCount(17);
      await expect(
        grid.getByRole("button", { name: /On Unrated · Off Fail/ }),
      ).toHaveCount(2);
    }
    if (index === 5) {
      const paths = modal.getByLabel("Shared and distinct tokens");
      await expect(paths).toContainText("Run limit 65,536");
      await expect(paths).toContainText("2,248 shared tokens");
      const widths = await paths
        .locator(".path-track")
        .evaluateAll((rows) => rows.map((row) => row.clientWidth));
      expect(widths[0]).toBeGreaterThan(300);
      expect(widths[1]).toBe(widths[0]);
      await expect(paths.getByRole("button")).toHaveText([
        /22,930 · End token/,
        /28,162 · End token/,
      ]);
    }
    if (index === 6) {
      const times = modal.getByLabel("Map build times");
      await expect(times).toContainText("6.46×");
      await expect(times).toContainText("5.87×");
      await expect(times).toContainText("81,185 matched prefixes");
    }
    await modal.locator(".example-detail .primary").click();
    await expect(page.locator(".filename span")).toHaveText(name + ".lsmap");
    if (index < 3) await expect(page.locator(".boundary")).toBeVisible();
    if (index === 3 || index === 4)
      await expect(page.getByLabel("Compare by")).toHaveValue("Verdict");
    if (index === 3) {
      await expect(page.locator(".legend")).toContainText("Pass → Fail62.96%");
      await page.getByTitle("Swap active and comparison maps").click();
      await expect(page.locator(".filename span")).toHaveText(
        "schedule-plain.lsmap",
      );
      await expect(page.locator(".legend")).toContainText("Fail → Pass62.96%");
    }
    if (index === 5) {
      await expect(page.locator(".versus")).toContainText(
        "First difference at token 2248",
      );
    }
    if (index === 6) {
      await expect(page.getByLabel("Recorded comparison")).toContainText(
        "6.46×",
      );
      await page.getByLabel("Close metadata").click();
    }
    await expect(page.getByRole("alert")).toHaveCount(0);
  }
  await page.getByRole("button", { name: "Examples", exact: true }).click();
  await page.getByText("Browse all 12 maps").click();
  await expect(page.locator(".library-row")).toHaveCount(12);
});

test("the guided examples open the exact setting, response and map status shown", async ({
  page,
}) => {
  const examples = page.getByRole("button", { name: "Examples", exact: true });
  const modal = page.getByRole("dialog", { name: "Recorded examples" });
  await examples.click();
  await modal.getByRole("button", { name: /Thinking on and off/ }).click();
  const cell = modal.getByRole("button", {
    name: /T 0.65 · Top-p 0.97 · Min-p 0.03/,
  });
  await cell.focus();
  await expect(modal.locator(".example-point")).toContainText(
    "T 0.65 · Top-p 0.97 · Min-p 0.03",
  );
  await cell.click();
  await expect(page.getByLabel("Compare by")).toHaveValue("Verdict");
  for (const [axis, value] of [
    ["Temperature", "0.65"],
    ["Top-p", "0.97"],
    ["Min-p", "0.03"],
  ]) {
    await expect(
      page.getByRole("textbox", { name: axis, exact: true }),
    ).toHaveValue(value);
  }
  await examples.click();
  await modal.getByRole("button", { name: /Trace long responses/ }).click();
  await modal.getByRole("button", { name: /Alternative.*28,162/ }).click();
  await expect(page.locator(".details .tiny").first()).toContainText(
    "28,162 tokens",
  );
  await expect(page.locator(".details .badge").first()).toHaveAttribute(
    "title",
    /model answer failed/,
  );
  await expect(page.locator("footer .ok")).toHaveAttribute(
    "title",
    /Every setting/,
  );
});

test("selection exports omit the transcript unless explicitly included", async ({
  page,
}) => {
  await page.getByLabel("Select map file").setInputFiles(maps("ratio-71"));
  await expect(page.locator(".filename span")).toHaveText("ratio-71.lsmap");
  await page.keyboard.press("p");
  await page.getByRole("button", { name: /Verdict 8.52%/ }).click();
  for (const include of [false, true]) {
    await page.getByTitle("Export selection as JSON").click();
    const modal = page.getByRole("dialog", { name: "Export selection" });
    await expect(modal.getByRole("checkbox")).not.toBeChecked();
    if (include) await modal.getByRole("checkbox").check();
    const download = page.waitForEvent("download");
    await modal.getByText("Download JSON").click();
    const record = JSON.parse(
      await readFile(await (await download).path(), "utf8"),
    );
    expect(record.answer.verdict).toBe("pass");
    expect(record.pinned.answer.verdict).toBe("fail");
    expect("ids" in record.answer).toBe(include);
    expect("text" in record.pinned.answer).toBe(include);
    expect("file" in record).toBe(include);
    expect("profile" in record.metadata).toBe(include);
  }
});

test("one-dimensional navigation stays on the selected interval", async ({
  page,
}) => {
  await page.keyboard.press("1");
  await page.getByLabel("Slice axis").selectOption("0");
  const rows = page.locator(".interval-scroll button");
  expect(await rows.count()).toBeGreaterThan(1);
  await rows.first().click();
  await expect(page.getByTitle("Previous interval")).toBeDisabled();
  await page.getByTitle("Next interval").click();
  await expect(rows.nth(1)).toHaveAttribute("aria-current", "true");
  await page.getByTitle("Previous interval").click();
  await expect(rows.first()).toHaveAttribute("aria-current", "true");
});

test("find typos, keyboard layout, task IDs and exact seeds without loading answer text", async ({
  page,
}) => {
  await page.keyboard.press("l");
  const modal = page.getByRole("dialog", { name: "Map library" });
  const query = modal.getByLabel("Find a map");
  const rows = modal.locator("button.library-grid");
  await expect(query).toBeFocused();
  await query.fill("qewn4 humaneval 154");
  await expect(rows).toHaveCount(1);
  await expect(rows.first()).toContainText("rotation");
  await expect(modal.locator(".results-note")).toContainText("1 close match");
  await query.fill("йцут4 154");
  await expect(rows).toHaveCount(1);
  await query.fill("nanbegie task:he76 seed:71");
  await expect(rows).toHaveCount(2);
  await query.fill("integer power");
  await expect(rows).toHaveCount(2);
  await query.fill("nanbeige he76 seed:72");
  await expect(rows).toHaveCount(0);
  await query.fill("seed:71 answers:>10 limit:>=16k");
  await expect(rows).toHaveCount(2);
  await modal.getByLabel("Map filter").selectOption("Strict");
  await expect(rows).toHaveCount(1);
  await modal
    .getByRole("button", { name: "Star power.lsmap", exact: true })
    .click();
  await modal.getByText("Clear filters").click();
  await modal.getByTitle("Starred", { exact: true }).click();
  await expect(rows).toHaveCount(1);
  await expect(rows).toContainText("power");
  await rows.click();
  await expect(page.locator(".filename span")).toHaveText("power.lsmap");
  await page.keyboard.press("l");
  await expect(modal.getByTitle("Starred", { exact: true })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await modal.getByTitle("Recent", { exact: true }).click();
  await expect(rows.first()).toContainText("power");
});

test("pick both sides of a comparison without leaving the library and cancel safely", async ({
  page,
}) => {
  await page.getByLabel("Browse maps").click();
  const modal = page.getByRole("dialog", { name: "Map library" });
  const input = modal.getByLabel("Find a map");
  const rows = modal.locator("button.library-grid");
  await modal.getByText("Compare two").click();
  await modal.getByLabel("Choose map A").click();
  await input.fill("primes seed:71");
  await expect(rows).toHaveCount(1);
  await input.press("Enter");
  await expect(modal.getByLabel("Choose map A")).toContainText("primes-71");
  await expect(input).toHaveValue("");
  await expect(rows.filter({ hasText: "ledger" })).toHaveCount(0);
  await input.fill("primes seed:137");
  await expect(rows).toHaveCount(1);
  await input.press("Enter");
  await expect(modal.getByLabel("Choose map B")).toContainText("primes-137");
  await modal.getByTitle("Swap selected maps").click();
  await expect(modal.getByLabel("Choose map A")).toContainText("primes-137");
  await input.press("Control+Enter");
  await expect(modal).toHaveCount(0);
  await expect(page.locator(".filename span")).toContainText("primes-137");
  await expect(page.locator(".versus")).toContainText("primes-71");
  await page.getByLabel("Compare by").selectOption("Verdict");
  await expect(page.locator(".legend")).toContainText("Pass → Fail100%");
  await page.getByLabel("Browse maps").click();
  await modal.getByLabel("Choose map A").click();
  await input.fill("ledger");
  await rows.click();
  await expect(modal.getByText("Compare maps", { exact: true })).toBeDisabled();
  await expect(modal.locator(".empty-library")).toContainText("matching axes");
  await page.keyboard.press("Escape");
  await expect(page.locator(".filename span")).toContainText("primes-137");
  await expect(page.locator(".versus")).toContainText("primes-71");
});

test("add files to a single map without replacing the open file", async ({
  page,
}) => {
  await page.getByLabel("Select map file").setInputFiles(maps("primes-71"));
  await expect(page.locator(".filename span")).toHaveText("primes-71.lsmap");
  await page.getByLabel("Browse maps").click();
  await page
    .getByLabel("Add local maps")
    .setInputFiles(maps("primes-137", "rotation"));
  await expect(page.locator(".library-row")).toHaveCount(3);
  await page.getByText("Compare two").click();
  await expect(page.locator("button.library-grid")).toHaveCount(2);
  await page
    .locator("button.library-grid")
    .filter({ hasText: "primes-137" })
    .click();
  await page.getByRole("button", { name: "Compare maps", exact: true }).click();
  await expect(page.locator(".filename span")).toHaveText("primes-71.lsmap");
  await expect(page.locator(".versus")).toContainText("primes-137");
});

test("a 1,500-entry collection renders a bounded list and searches beyond the first page", async ({
  page,
}) => {
  test.setTimeout(90000);
  await page.setViewportSize({ width: 1280, height: 720 });
  const buffer = await readFile(maps("primes-71")[0]);
  const files = Array.from({ length: 1500 }, (_, i) => ({
    name: "Study " + (i % 16) + " · batch-" + i + ".lsmap",
    mimeType: "application/octet-stream",
    buffer,
  }));
  await page.getByLabel("Select map file").setInputFiles(files);
  await expect(page.locator(".position")).toHaveText("1 of 1,500", {
    timeout: 30000,
  });
  const layout = await navigationLayout(page);
  await jump(page, "999");
  await expect(page.locator(".position")).toHaveText("999 of 1,500");
  await page.getByTitle("Next map", { exact: true }).click();
  await expect(page.locator(".position")).toHaveText("1,000 of 1,500");
  expect(await navigationLayout(page)).toEqual(layout);
  await jump(page, "1,001");
  await expect(page.locator(".filename span")).toHaveText("batch-1000.lsmap");
  await jump(page, "1");
  await expect(page.locator(".position")).toHaveText("1 of 1,500");
  await page.getByLabel("Browse maps").click();
  const modal = page.getByRole("dialog", { name: "Map library" });
  await expect(modal.locator(".results-note")).not.toContainText("Reading", {
    timeout: 30000,
  });
  const rows = modal.locator("button.library-grid");
  expect(await rows.count()).toBeLessThan(35);
  await modal.getByLabel("Find a map").press("ArrowUp");
  await expect(rows.last()).toContainText("batch-1499");
  await modal.getByLabel("Find a map").fill("bacth 1497 qewn4");
  await expect(rows).toHaveCount(1);
  await expect(rows.first()).toContainText("batch-1497");
  await modal.getByLabel("Find a map").press("Enter");
  await expect(page.locator(".filename span")).toContainText("batch-1497");
  await page.getByLabel("Reset library filters").click();
  await expect(page.locator(".position")).toHaveText("1,498 of 1,500");
  await page.keyboard.press("l");
  await expect(modal.locator(".library-row.current")).toContainText(
    "batch-1497",
  );
  expect(
    await modal.evaluate((e) => e.scrollWidth - e.clientWidth),
  ).toBeLessThanOrEqual(1);
});

test("separate the observed answer length from a token limit and filter outcomes", async ({
  page,
}) => {
  await page.keyboard.press("l");
  const modal = page.getByRole("dialog", { name: "Map library" });
  const query = modal.getByLabel("Find a map");
  const rows = modal.locator("button.library-grid");
  await modal.getByLabel("Filter by outcome").selectOption("Mixed verdicts");
  await expect(modal.locator(".results-note")).not.toContainText(
    "Checking outcomes",
    { timeout: 30000 },
  );
  await expect(rows).toHaveCount(7);
  await query.fill("tokens:>=14000");
  await expect(rows).toHaveCount(2);
  await expect(rows.first()).toContainText("rotation");
  await modal.getByLabel("Sort maps").selectOption("Longest answer");
  await expect(rows.first()).toContainText("schedule");
  await modal.getByLabel("Filter by outcome").selectOption("Hit token limit");
  await expect(rows).toHaveCount(1);
  await expect(rows).toContainText("1 unrated");
  await modal.getByText("Clear filters").click();
  await modal.getByLabel("Sort maps").selectOption("Longest answer");
  await expect(rows.first()).toContainText("28,162");
  await expect(rows.first()).toContainText("ledger");
});

test("Enter during indexing selects one result and respects cancellation", async ({
  page,
}) => {
  // Hold only catalog requests. Actual file parsing and keyboard behavior run normally.
  await page.addInitScript(() => {
    const pending: (() => void)[] = [];
    Worker.prototype.postMessage = new Proxy(Worker.prototype.postMessage, {
      apply(send, worker, args) {
        if (args[0]?.catalog) {
          pending.push(() => Reflect.apply(send, worker, args));
          return;
        }
        return Reflect.apply(send, worker, args);
      },
    });
    window.addEventListener("resume-catalog", () => {
      pending.splice(0).forEach((send) => send());
    });
  });
  await page.reload();
  await expect(page.locator(".position")).toHaveText("1 of 12");
  await page.keyboard.press("l");
  const modal = page.getByRole("dialog", { name: "Map library" });
  const field = modal.getByLabel("Find a map");
  const status = modal.locator(".results-note");
  await modal.getByText("Compare two").click();
  await modal.getByLabel("Choose map A").click();
  await field.fill("task:he154");
  await field.press("Enter");
  await expect(status).toContainText("Waiting for results");
  await field.press("Escape");
  await expect(status).toContainText("Reading");
  await field.press("Enter");
  await field.fill("task:he129");
  await expect(status).toContainText("Reading");
  await page.evaluate(() => window.dispatchEvent(new Event("resume-catalog")));
  await expect(modal.locator("button.library-grid")).toHaveCount(1);
  await expect(modal.getByLabel("Choose map A")).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await expect(modal.getByLabel("Choose map A")).toContainText("power");
  await page.reload();
  await expect(page.locator(".position")).toHaveText("1 of 12");
  await page.keyboard.press("l");
  await modal.getByText("Compare two").click();
  await modal.getByLabel("Choose map A").click();
  await field.fill("task:he76 strict");
  await field.press("Enter");
  await expect(status).toContainText("Waiting for results");
  await page.evaluate(() => window.dispatchEvent(new Event("resume-catalog")));
  await expect(modal.getByLabel("Choose map B")).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await expect(modal.locator("button.library-grid").first()).toContainText(
    "power-fast",
  );
});

test("matching prompts take priority when choosing a comparison", async ({
  page,
}) => {
  await page.keyboard.press("l");
  await page.getByText("Compare two").click();
  await page.getByLabel("Choose map A").click();
  await page.getByLabel("Find a map").fill("task:he76 strict");
  await expect(page.locator("button.library-grid")).toHaveCount(1);
  await page.getByLabel("Find a map").press("Enter");
  const match = page.locator("button.library-grid").first();
  await expect(match).toContainText("power-fast");
  await expect(match).toContainText("Same prompt");
  await match.click();
  await page.getByText("Compare maps", { exact: true }).click();
  await expect(page.locator(".legend")).toContainText("Same tokens100%");
  await expect(page.locator(".filename span")).toContainText("power.lsmap");
});
