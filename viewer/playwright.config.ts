import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "tests",
  timeout: 60000,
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
