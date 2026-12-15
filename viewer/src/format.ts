import { type Answer } from "./data";
export const pct = (x: number) =>
  x === 0
    ? "0%"
    : x > 0.99995 && x < 1 - 1e-12
      ? ">99.99%"
      : x < 0.0001
        ? "<0.01%"
        : (x * 100).toLocaleString("en", { maximumFractionDigits: 2 }) + "%";
export const format = (x: bigint | number) => x.toLocaleString("en");
export const gradeOf = (a: Answer) =>
  a.verdict === "pass" ? "Pass" : a.verdict === "fail" ? "Fail" : "Unrated";
export const gradeHint = {
  Pass: "The model answer passed the recorded check",
  Fail: "The model answer failed the recorded check",
  Unrated: "No pass or fail verdict is available for this answer",
};
export const stopHint = {
  eog: "The model emitted an end token",
  limit: "Generation stopped at the configured token limit",
};
export const coverageHint = (complete: boolean) =>
  complete
    ? "Every setting has a recorded output, including any that reached the token limit"
    : "Some settings have no recorded output yet";
export const asText = (v: string) => v.trim() || "(empty output)";
