import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { viteSingleFile } from "vite-plugin-singlefile";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

// Never scan a user's files for examples. The reviewed catalog is the only input.
function examples() {
  const file = (name: string) =>
    readFileSync(
      fileURLToPath(new URL("../examples/" + name, import.meta.url)),
    );
  const catalog = JSON.parse(file("catalog.json").toString("utf8"));
  const rows = Object.keys(catalog).map((name) => {
    if (!/^[a-z0-9-]+$/.test(name)) throw Error("Invalid example name");
    const bytes = file(name + ".lsmap");
    if (
      createHash("sha256").update(bytes).digest("hex") !== catalog[name].sha256
    )
      throw Error("Example checksum mismatch: " + name);
    return [name + ".lsmap", bytes.toString("base64")];
  });
  return [
    {
      tag: "script",
      attrs: { id: "lsm-examples", type: "application/json" },
      children: JSON.stringify(rows),
      injectTo: "body-prepend" as const,
    },
  ];
}

export default defineConfig({
  base: "./",
  assetsInclude: ["**/*.lsmap"],
  plugins: [
    react(),
    viteSingleFile(),
    {
      name: "reviewed-examples",
      transformIndexHtml: { order: "post", handler: examples },
    },
  ],
  worker: { format: "iife" },
  build: {
    target: "es2022",
    assetsInlineLimit: 100000000,
    cssCodeSplit: false,
    reportCompressedSize: true,
  },
});
