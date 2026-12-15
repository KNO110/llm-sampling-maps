import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "tests",
  timeout: 90000,
  // Headless CI renders WebGL in software while map workers validate the next file.
  expect: { timeout: 15000 },
  workers: 1,
  reporter: "list",
  outputDir: "../output/playwright/tests",
  use: {
    viewport: { width: 1440, height: 900 },
    channel: process.env.LSM_BROWSER,
    launchOptions: {
      args: ["--enable-unsafe-swiftshader", "--use-angle=swiftshader"],
    },
    screenshot: "only-on-failure",
  },
});
