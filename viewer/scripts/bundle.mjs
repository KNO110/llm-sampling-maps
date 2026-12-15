import { readFileSync, writeFileSync, copyFileSync } from "node:fs";
let html = readFileSync("dist/index.html", "utf8");
const licenseList = [
  "react",
  "react-dom",
  "scheduler",
  "three",
  "lucide-react",
  "fzstd",
  "@fontsource/ibm-plex-mono",
  "@fontsource-variable/manrope",
];
const licenses =
  licenseList
    .map(
      (name) =>
        name + "\n" + readFileSync("node_modules/" + name + "/LICENSE", "utf8"),
    )
    .join("\n\n") +
  "\n\nHumanEval\n" +
  readFileSync("../licenses/human-eval.txt", "utf8");
html = html.replace(
  "</body>",
  '<script type="text/plain" id="third-party-licenses">' +
    licenses.replace(/<\/script/gi, "<\\/script") +
    "</script></body>",
);
if (!html.includes("<!--LSM_DATA-->"))
  html = html.replace("<body>", "<body><!--LSM_DATA-->");
if (
  !html.includes("<!--LSM_DATA-->") ||
  /<script[^>]+ src=|<link[^>]+(stylesheet|modulepreload)/.test(html)
)
  throw new Error("expected a standalone page");
writeFileSync("dist/index.html", html);
copyFileSync("dist/index.html", "../python/sampling_maps/viewer.html");
