import { test, expect, type Page } from "@playwright/test";
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const index = resolve("dist/index.html");
const demo = "https://kno110.github.io/llm-sampling-maps/";

async function serveDemo(page: Page) {
  const unexpected: string[] = [];
  await page.route("**/*", async (route) => {
    const url = new URL(route.request().url());
    if (
      url.origin + url.pathname === demo &&
      route.request().isNavigationRequest()
    ) {
      return route.fulfill({ path: index, contentType: "text/html" });
    }
    unexpected.push(url.href);
    await route.abort();
  });
  return unexpected;
}

test("the demo home identifies the current experiment on a phone", async ({
  page,
}) => {
  const unexpected = await serveDemo(page);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(demo);
  await expect(page.locator(".filename small")).toHaveText("HumanEval 76");
  await expect(page.locator(".filename")).toBeVisible();
  await expect(page.locator(".position")).toHaveText("1 of 12");
  await expect(page.getByLabel("Boundary inspection")).toHaveCount(0);
  await expect(page.getByRole("link", { name: "GitHub" })).toBeVisible();
  await page.goto(demo + "?example=joint-change");
  await expect(page.getByLabel("Boundary inspection")).toBeVisible();
  await expect(page.locator(".filename small")).toHaveText("HumanEval 129");
  await page.evaluate(() => document.fonts.ready);
  for (const width of [320, 390, 640, 820, 1024]) {
    await page.setViewportSize({ width, height: 844 });
    for (const element of [".topbar", "footer"]) {
      expect(
        await page
          .locator(element)
          .evaluate((el) => el.scrollWidth <= el.clientWidth),
      ).toBe(true);
    }
  }
  expect(unexpected).toEqual([]);
});

test("the hosted demo opens the README comparison without fetching data", async ({
  page,
}) => {
  const unexpected = await serveDemo(page);
  await page.goto(demo + "?example=power");
  await expect(page.locator(".filename span")).toHaveText("power.lsmap");
  await expect(
    page.getByRole("link", { name: "Project on GitHub" }),
  ).toHaveAttribute("href", "https://github.com/KNO110/llm-sampling-maps");
  const probes = page.getByLabel("Boundary inspection");
  await expect(probes).toBeVisible();
  await expect(page.locator(".measured-legend")).toContainText("8.04%");
  for (const [label, grade] of [
    ["A · Reference", "pass"],
    ["T only", "pass"],
    ["Min-p only", "pass"],
    ["B · Change", "fail"],
  ]) {
    await probes.getByRole("button", { name: new RegExp(label) }).click();
    await expect(page.locator(".badge").first()).toHaveText(grade);
  }
  await expect(page.locator(".position")).toHaveText("1 of 12");
  expect(unexpected).toEqual([]);
});

test("demo links select the requested experiment and ignore arbitrary URLs", async ({
  page,
}) => {
  const unexpected = await serveDemo(page);
  for (const name of [
    "joint-change",
    "rotation",
    "primes-71",
    "schedule",
    "ledger",
    "decode-fast",
    "ratio-71",
  ]) {
    await page.goto(demo + "?example=" + name);
    await expect(page.locator(".filename span")).toHaveText(name + ".lsmap");
    if (["joint-change", "rotation"].includes(name))
      await expect(page.getByLabel("Boundary inspection")).toBeVisible();
    if (["primes-71", "schedule"].includes(name))
      await expect(page.getByLabel("Compare by")).toHaveValue("Verdict");
    if (name === "ledger")
      await expect(page.locator(".versus")).toContainText(
        "First difference at token 2248",
      );
    if (name === "decode-fast")
      await expect(page.getByLabel("Recorded comparison")).toBeVisible();
  }
  await page.goto(demo + "?example=https://invalid.example/private.lsmap");
  await expect(page.locator(".filename span")).toHaveText("power.lsmap");
  await expect(page.getByLabel("Boundary inspection")).toHaveCount(0);
  expect(unexpected).toEqual([]);
});

test("an embedded collection takes priority over a demo link", async ({
  page,
}) => {
  const file = resolve("../out/collection.html");
  test.skip(!existsSync(file), "Requires the exported ratio collection");
  await page.context().setOffline(true);
  await page.goto(pathToFileURL(file).href + "?example=power");
  await expect(page.locator(".filename span")).toHaveText("ratio-71.lsmap");
  await expect(page.locator(".position")).toHaveText("1 of 2");
});
