import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { viteSingleFile } from "vite-plugin-singlefile";

export default defineConfig({
  base: "./",
  assetsInclude: ["**/*.lsmap"],
  plugins: [react(), viteSingleFile()],
  worker: { format: "iife" },
  build: {
    target: "es2022",
    assetsInlineLimit: 100000000,
    cssCodeSplit: false,
    reportCompressedSize: true,
  },
});
