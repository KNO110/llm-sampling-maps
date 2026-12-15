export type Outcomes = {
  pass: number;
  fail: number;
  unrated: number;
  capped: number;
  longest: number;
};
export type Preview = {
  model: string;
  task: string;
  question?: string;
  prompt?: string;
  seed?: number;
  limit?: number;
  mode: "strict" | "fast";
  thinking: boolean | null;
  complete: boolean;
  answers: number;
  regions: number;
  axes: string;
  points: string;
};
const aliases = new Map(
  Object.entries({
    nanbeige: "Nanbeige4.3-3B",
    nanbeigeq6: "Nanbeige4.3-3B · Q6_K",
    nanbeigeq8: "Nanbeige4.3-3B · Q8_0",
    nanbeigebf16: "Nanbeige4.3-3B · BF16",
    qwen06: "Qwen3-0.6B",
    qwen06q8: "Qwen3-0.6B · Q8_0",
    qwen17: "Qwen3-1.7B",
    qwen4: "Qwen3-4B",
    qwen8: "Qwen3-8B",
    qwen30moe: "Qwen3-30B-A3B",
    qwen4_35b: "Qwen4-35B-A3B",
    qwen35hybrid: "Qwen3.5-2B",
    smol: "SmolLM2-360M",
    phi: "Phi-3.5 Mini",
    mistral: "Mistral-7B",
  }),
);
export const displayName = (alias: string) => aliases.get(alias) ?? alias;
export const taskSummaries = new Map([
  ["he76", "HumanEval/76 · Is x an integer power of n?"],
  ["he129", "HumanEval/129 · Find the smallest path in a grid"],
  ["he154", "HumanEval/154 · Match a string or one of its rotations"],
  ["he96", "HumanEval/96 · List the primes below n"],
  ["he38", "HumanEval/38 · Decode a cyclic string transformation"],
  ["schedule", "Choose non-overlapping jobs for maximum total weight"],
  ["ledger", "Track range sums across versions of a ledger"],
]);
export type Row = {
  i: number;
  file: File;
  name: string;
  category: string;
  summary: Preview | null | undefined;
  outcomes?: Outcomes | null;
  terms: string[];
  model: string;
  searchable: string;
};

const normalize = (text: string) =>
  text
    .normalize("NFKC")
    .toLowerCase()
    .replace(/\.lsmap$/, "");
const words = (s: string) => normalize(s).match(/[\p{L}\d]+/gu) ?? [];
const keys = new Map(
  Array.from("йцукенгшщзхъфывапролджэячсмитьбю").map((ch, i) => [
    ch,
    "qwertyuiop[]asdfghjkl;'zxcvbnm,."[i],
  ]),
);
const latin = (term: string) =>
  Array.from(term, (ch) => keys.get(ch) ?? ch).join("");
const aliasesForSearch: Record<string, string> = {
  квен: "qwen",
  нанбейдж: "nanbeige",
  сид: "seed",
  математика: "math",
  код: "programming",
  арифметика: "arithmetic",
  сетка: "grid",
  полная: "complete",
  неполная: "partial",
  расписание: "schedule",
  рассуждения: "thinking",
};

export function indexRow(file: File, i: number, summary?: Preview | null): Row {
  const split = file.name.indexOf(" · ");
  const name = split >= 0 ? file.name.slice(split + 3) : file.name;
  const model = summary ? displayName(summary.model) : "";
  const task = summary?.task || "";
  const he = /(?:^|[^a-z])(?:he|humaneval)[-_ /]?(\d+)/i.exec(
    task + " " + name,
  )?.[1];
  const category =
    split >= 0
      ? file.name.slice(0, split)
      : he
        ? "HumanEval"
        : task === "ratio"
          ? "Arithmetic"
          : task === "ledger"
            ? "Versioned ledger"
            : task === "schedule"
              ? "Job scheduling"
              : "";
  const text = [
    name.replace(/\.lsmap$/i, ""),
    category,
    model,
    task,
    summary?.model,
    summary?.seed,
    summary?.limit,
    summary?.mode,
    summary?.question,
    taskSummaries.get(task),
    he ? "HumanEval human eval he" + he + " humaneval" + he + " " + he : "",
    summary?.thinking === true
      ? "thinking on"
      : summary?.thinking === false
        ? "thinking off"
        : "",
    summary ? (summary.complete ? "complete" : "partial") : "",
    summary?.seed !== undefined ? "seed" + summary.seed : "",
    summary?.limit && summary.limit % 1024 === 0
      ? summary.limit / 1024 + "k"
      : "",
    summary?.model === "qwen4_35b" ? "qwen4 q4 35b a3b" : "",
  ]
    .filter((x) => x != null)
    .join(" ");
  const terms = new Set(words(text));
  for (const token of Array.from(terms)) {
    if (token.length > 3 && /\d/.test(token)) {
      for (const part of token.match(/\d+|[^\d]+/g) ?? []) terms.add(part);
    }
  }
  return {
    i,
    file,
    name,
    category,
    summary,
    terms: [...terms],
    model,
    searchable: normalize(text),
  };
}

// Bounded optimal string alignment distance. An adjacent swap counts as one edit.
// A query never changes digits, which distinguish seeds, model sizes and task IDs.
function near(a: string, b: string, budget: number): boolean {
  if (
    Math.abs(a.length - b.length) > budget ||
    a.replace(/\D/g, "") !== b.replace(/\D/g, "")
  )
    return false;
  let previousPrevious: number[] = [];
  let previous = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    const current = [i];
    let best = i;
    for (let j = 1; j <= b.length; j++) {
      let d = Math.min(
        current[j - 1] + 1,
        previous[j] + 1,
        previous[j - 1] + Number(a[i - 1] !== b[j - 1]),
      );
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1])
        d = Math.min(d, previousPrevious[j - 2] + 1);
      current.push(d);
      best = Math.min(best, d);
    }
    if (best > budget) return false;
    previousPrevious = previous;
    previous = current;
  }
  return previous[b.length] <= budget;
}

export type Filters = {
  search: string;
  group: string;
  model: string;
  seed: string;
  outcome: string;
  filter: string;
  order: string;
  scope: "all" | "stars" | "recent";
};
export const initialFilters: Filters = {
  search: "",
  filter: "All maps",
  order: "Original order",
  model: "",
  seed: "",
  outcome: "",
  group: "",
  scope: "all",
};

type Test = (row: Row) => number;

export function relation(a?: Row, b?: Row) {
  if (a?.summary?.prompt && a.summary.prompt === b?.summary?.prompt)
    return "Same prompt";
  if (a?.summary?.task && a.summary.task === b?.summary?.task)
    return "Same task";
  if (a?.summary?.prompt && b?.summary?.prompt) return "Different prompts";
  return "";
}

function affinity(reference: Row, item: Row) {
  const kind = relation(reference, item);
  return kind === "Same prompt" ? 0 : kind === "Same task" ? 1 : 2;
}

function wordTest(term: string): Test {
  const numeric = /^\d+$/.test(term);
  const variants = [term];
  if (/[а-яё]/i.test(term)) {
    variants.push(latin(term));
    const alias = aliasesForSearch[term.replace(/\d+$/, "")];
    if (alias) variants.push(alias + term.replace(/\D/g, ""));
  }
  const scores = new Map<string, number>();
  function score(word: string) {
    const cached = scores.get(word);
    if (cached !== undefined) return cached;
    let cost = Infinity;
    for (const v of variants) {
      if (word === v) {
        cost = 0;
        break;
      }
      if (
        numeric ||
        (/^(he|seed|humaneval)\d+$/.test(v) &&
          word.replace(/\D/g, "") !== v.replace(/\D/g, ""))
      )
        continue;
      if (word.startsWith(v)) {
        cost = Math.min(cost, 1);
        continue;
      }
      if (v.length >= 3 && word.includes(v)) {
        cost = Math.min(cost, 2);
        continue;
      }
      if (
        v.length >= 4 &&
        v.length <= 40 &&
        word.length >= 3 &&
        near(v, word, v.length >= 8 ? 2 : 1)
      )
        cost = Math.min(cost, 1000);
    }
    scores.set(word, cost);
    return cost;
  }
  return (row) => {
    let cost = Infinity;
    for (const word of row.terms) {
      cost = Math.min(cost, score(word));
      if (!cost) return cost;
    }
    return cost;
  };
}

function testsFor(query: string): Test[] {
  const tests: Test[] = [];
  const normalized = normalize(query.trim()).replace(/(\d),(?=\d{3}\b)/g, "$1");
  for (const match of normalized.matchAll(/"([^"]+)"|(\S+)/g)) {
    if (match[1]) {
      const exact = match[1];
      tests.push((row) => (row.searchable.includes(exact) ? 0 : Infinity));
      continue;
    }
    const token = match[2];
    const numeric =
      /^(seed|limit|answers|regions|tokens):([<>]=?|=)?(\d+)(k?)$/.exec(token);
    if (numeric) {
      const field = numeric[1] as
        "seed" | "limit" | "answers" | "regions" | "tokens";
      const bound = Number(numeric[3]) * (numeric[4] ? 1024 : 1);
      tests.push((row) => {
        const n =
          field === "tokens" ? row.outcomes?.longest : row.summary?.[field];
        if (n === undefined) return Infinity;
        const op = numeric[2];
        const ok =
          op === ">"
            ? n > bound
            : op === ">="
              ? n >= bound
              : op === "<"
                ? n < bound
                : op === "<="
                  ? n <= bound
                  : n === bound;
        return ok ? 0 : Infinity;
      });
      continue;
    }
    const clause = /^(seed|limit|answers|model|study|task|mode):(.+)$/.exec(
      token,
    );
    if (clause) {
      const [, key, search] = clause;
      tests.push(({ summary: v, model, category }) => {
        if (key === "model")
          return normalize(model + " " + (v?.model ?? "")).includes(search)
            ? 0
            : Infinity;
        if (key === "study")
          return normalize(category).includes(search) ? 0 : Infinity;
        if (key === "task")
          return normalize(v?.task ?? "").includes(search) ? 0 : Infinity;
        return String(v?.[key as "seed" | "limit" | "answers" | "mode"]) ===
          search
          ? 0
          : Infinity;
      });
    } else {
      for (const term of words(token)) tests.push(wordTest(term));
    }
  }
  return tests;
}

const collate = new Intl.Collator("en", { numeric: true, sensitivity: "base" });
export function searchRows(
  items: Row[],
  filters: Filters,
  original: Preview | null | undefined,
  favorites: Set<File>,
  recent: File[],
  pairWith?: Row,
) {
  const tests = testsFor(filters.search);
  const found: { row: Row; score: number }[] = [];
  const { filter, group, model, seed, scope, order } = filters;
  for (const row of items) {
    const s = row.summary;
    const counts = row.outcomes;
    if (filters.outcome) {
      if (!counts) continue;
      if (filters.outcome === "Mixed verdicts" && !(counts.pass && counts.fail))
        continue;
      if (filters.outcome === "Failed answer" && !counts.fail) continue;
      if (
        filters.outcome === "All pass" &&
        !(s?.complete && counts.pass && !counts.fail && !counts.unrated)
      )
        continue;
      if (filters.outcome === "Has unrated" && !counts.unrated) continue;
      if (filters.outcome === "Hit token limit" && !counts.capped) continue;
    }
    if (
      pairWith &&
      (pairWith.i === row.i || !s || s.axes !== pairWith.summary?.axes)
    )
      continue;
    if (
      (group && row.category !== group) ||
      (model && row.model !== model) ||
      (seed && String(s?.seed) !== seed)
    )
      continue;
    if (scope === "stars" && !favorites.has(row.file)) continue;
    if (scope === "recent" && !recent.includes(row.file)) continue;
    if (filter === "Same axes" && (!s || s.axes !== original?.axes)) continue;
    if (
      (filter === "Complete" && !s?.complete) ||
      (filter === "Partial" && s?.complete !== false)
    )
      continue;
    if (
      (filter === "Thinking on" && s?.thinking !== true) ||
      (filter === "Thinking off" && s?.thinking !== false)
    )
      continue;
    if (
      (filter === "Strict" && s?.mode !== "strict") ||
      (filter === "Fast" && s?.mode !== "fast")
    )
      continue;
    let score = 0;
    for (const test of tests) {
      score += test(row);
      if (!Number.isFinite(score)) break;
    }
    if (Number.isFinite(score)) found.push({ row, score });
  }
  found.sort((a, b) => {
    const x = a.row,
      y = b.row;
    if (Math.floor(a.score / 1000) !== Math.floor(b.score / 1000))
      return a.score - b.score;
    if (order === "Recently added") return y.i - x.i;
    if (order === "Name") return collate.compare(x.name, y.name);
    if (order === "Most answers")
      return (y.summary?.answers ?? 0) - (x.summary?.answers ?? 0);
    if (order === "Longest limit")
      return (y.summary?.limit ?? 0) - (x.summary?.limit ?? 0);
    if (order === "Longest answer")
      return (y.outcomes?.longest ?? 0) - (x.outcomes?.longest ?? 0);
    if (order === "Seed")
      return (x.summary?.seed ?? 0) - (y.summary?.seed ?? 0);
    if (pairWith && a.score === b.score) {
      const difference = affinity(pairWith, x) - affinity(pairWith, y);
      if (difference) return difference;
    }
    if (scope === "recent")
      return recent.indexOf(x.file) - recent.indexOf(y.file);
    return a.score - b.score;
  });
  return {
    results: found.map((r) => r.row),
    approximate: new Set(
      found.filter((r) => r.score >= 1000).map((r) => r.row.i),
    ),
  };
}
