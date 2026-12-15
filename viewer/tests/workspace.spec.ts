import { test, expect } from "@playwright/test";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { readFile } from "node:fs/promises";

const maps = (...names: string[]) =>
  names.map((n) => resolve("../examples/" + n + ".lsmap"));
test.beforeEach(async ({ page }) => {
  await page.context().setOffline(true);
  await page.goto(pathToFileURL(resolve("dist/index.html")).href);
  await expect(page.locator(".filename span")).toHaveText("ratio-71.lsmap");
});

test("retain color, viewpoint and answer filters across maps and comparison", async ({
  page,
}) => {
  const color = page.getByLabel("Color by");
  const temperature = page.getByRole("textbox", { name: "Temperature" });
  await page
    .getByLabel("Select map file")
    .setInputFiles(maps("ratio-71", "ratio-42", "power"));
  await expect(page.getByLabel("Active map")).toBeVisible();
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
  await page.getByLabel("Compare with another map").selectOption("0");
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

test("key navigation, resizable inspector and precise controls", async ({
  page,
}) => {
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

test("desktop examples expose the measured failure, full outputs and both token differences", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1280, height: 720 });
  await page.getByRole("button", { name: "Examples", exact: true }).click();
  await expect(page.locator(".example-bars button")).toHaveCount(12);
  await page.getByRole("button", { name: "Inspect the failure" }).click();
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

test("selection exports omit the transcript unless explicitly included", async ({
  page,
}) => {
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
