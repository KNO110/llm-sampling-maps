import { binary } from "./geometry.generated";

export type Axis = { range?: [number, number]; grid?: number[] };
export type Point = [number, number, number];
export type Answer = {
  ids: number[];
  text: string;
  stop: "eog" | "limit";
  verdict?: "pass" | "fail" | "ungraded" | "error" | "timeout" | null;
};
type SavedEvidence = {
  anchor: Point;
  result: null | {
    point?: Point;
    upper: number | null;
    lower: number | null;
    first_difference?: number;
    status: string;
  };
};
export type Meta = {
  checker?:unknown;
  frontier_lcp?: [number, number, number, number][];
  token_certificate?: SavedEvidence;
  verdict_certificate?: SavedEvidence;
  thinking?: boolean | null;
  thinking_opened?: boolean;
  anchor?: Point;
  mode: "strict" | "fast";
  seed: number;
  top_k: number;
  max_tokens: number;
  goal?: string;
  profile: {
    backend?: string;
    model_sha256?: string;
    revision?: string;
    kv?: string;
    stream_width?: number;
    parallel?: number;
    source?: { id?: string };
  };
  example?: { alias: string; question?: string; task: string; target?: number };
  prompt_sha256?: string;
  window?: unknown;
  source_domain?: unknown;
  measurement?: {
    map_s?: number;
    total_s?: number;
    reference_time?: number;
    reference_total?: number;
    ordered_tree?: string;
    compared_prefixes?: number;
  };
  stats?: {
    attempts?: number;
    nodes?: number;
    seconds?: number;
    reason?: string;
    depths?: Record<string, number>;
    last_backend?: {
      replayed_tokens?: number;
      peak_device_bytes?: number;
      decode_calls?: number;
    };
  };
};
export type Parsed = {
  axes: Axis[];
  metadata: Meta;
  answers: Answer[];
  buffer: ArrayBuffer;
  total: bigint;
  counts: bigint[];
  nodes: number;
  offset: number;
  n: number;
};
export type MapData = Parsed & {
  rows: Uint32Array;
  lookup: (q: Point) => number;
  name: string;
};
export const names = ["Temperature", "Top-p", "Min-p"];
export const fields = ["temperature", "top_p", "min_p"];
export const dims = [0, 1, 2] as const;
const bytes = new ArrayBuffer(4);
const u = new Uint32Array(bytes);
const f = new Float32Array(bytes);
export function bits(v: number) {
  f[0] = v || 0;
  return u[0];
}
export function val(i: number) {
  u[0] = i;
  return f[0];
}
export const len = (a: Axis) =>
  a.grid ? a.grid.length : a.range![1] - a.range![0] + 1;
export const raw = (a: Axis, i: number) =>
  a.grid ? a.grid[i] : a.range![0] + i;
export const at = (a: Axis, i: number) => val(raw(a, i));
export function tick(a: Axis, index: number) {
  const width = at(a, len(a) - 1) - at(a, 0);
  const x = at(a, index);
  if (!width) return number(x);
  if (x > 0 && x < 0.0001) return x.toExponential(1);
  const places = Math.max(2, Math.min(9, Math.ceil(-Math.log10(width)) + 2));
  return String(+x.toFixed(places));
}
export function number(v: number) {
  for (let n = 1; n < 10; n++) {
    const s = String(+v.toPrecision(n));
    if (bits(+s) === bits(v)) return s;
  }
  return String(v);
}
export function seek(a: Axis, x: number, snap = false) {
  if (!Number.isFinite(x) || x < 0 || !Number.isFinite(Math.fround(x))) return -1;
  const b = bits(x);
  if (a.range)
    return snap
      ? Math.min(len(a) - 1, Math.max(0, b - a.range[0]))
      : b < a.range[0] || b > a.range[1]
        ? -1
        : b - a.range[0];
  let i = 0,
    j = len(a);
  while (i < j) {
    const m = (i + j) >>> 1;
    if (raw(a, m) < b) i = m + 1;
    else j = m;
  }
  if (raw(a, i) === b) return i;
  if (!snap) return -1;
  if (i === len(a)) return i - 1;
  return i > 0 && x - at(a, i - 1) <= at(a, i) - x ? i - 1 : i;
}
export function anchor(axes: Axis[], target?: Point): Point {
  return dims.map((i) => {
    const n = seek(axes[i], (target ?? [1, 0.95, 0.05])[i]);
    return n >= 0 ? n : Math.floor((len(axes[i]) - 1) / 2);
  }) as Point;
}
export function completion(a: Answer, meta: Meta) {
  if (!meta.thinking)
    return { state: "Disabled", text: a.stop === "eog" ? a.text.trim() : "" };
  const end = a.text.indexOf("</think>");
  if (end >= 0) {
    const active = a.text
      .slice(0, end)
      .trim()
      .replace(/^<think>/, "")
      .trim();
    return {
      state: active ? "Active" : "Empty",
      text: a.stop === "eog" ? a.text.slice(end + 8).trim() : "",
    };
  }
  if (
    meta.thinking_opened ||
    meta.example?.alias?.startsWith("nanbeige") ||
    a.text.trimStart().startsWith("<think>")
  )
    return { state: "Unfinished", text: "" };
  return { state: "Absent", text: a.stop === "eog" ? a.text.trim() : "" };
}
export function answerText(a: Answer, meta: Meta) {
  if (!meta.thinking) return a.text;
  return completion(a, meta).text || "No complete final answer";
}
export const coord = (d: MapData, q: Point) =>
  q.map((v, i) => at(d.axes[i], v));
export const sizes = (d: MapData) => d.axes.map(len);
export function ratio(a: Axis, x: number, ordinal = false) {
  if (len(a) === 1) return 0.5;
  return ordinal
    ? x / (len(a) - 1)
    : (at(a, x) - at(a, 0)) / (at(a, len(a) - 1) - at(a, 0));
}
export function edge(a: Axis, i: number, ordinal = false) {
  if (i === 0) return 0;
  if (i === len(a)) return 1;
  if (ordinal) return i / len(a);
  return (ratio(a, i - 1) + ratio(a, i)) / 2;
}
export function indexAt(a: Axis, v: number, ordinal = false) {
  v = Math.max(0, Math.min(1, v));
  if (ordinal) return Math.min(len(a) - 1, Math.floor(v * len(a)));
  return seek(a, at(a, 0) + v * (at(a, len(a) - 1) - at(a, 0)), true);
}
export function pointIn(rows: Uint32Array, row: number, q: Point): Point {
  return dims.map((i) =>
    Math.max(
      rows[row * 7 + i * 2],
      Math.min(rows[row * 7 + i * 2 + 1] - 1, q[i]),
    ),
  ) as Point;
}
export function firstDifference(a: Answer, b: Answer) {
  let j = 0;
  while (j < a.ids.length && j < b.ids.length && a.ids[j] === b.ids[j]) j++;
  return j === a.ids.length && j === b.ids.length && a.stop === b.stop ? -1 : j;
}
export const labelOf = (map: MapData, q: Point) =>
  map.rows[map.lookup(q) * 7 + 6];
const units = (b: number) => {
  const e = b >>> 23;
  return e ? BigInt(0x800000 | (b & 0x7fffff)) << BigInt(e - 1) : BigInt(b);
};
type Nearest = {
  distance: bigint;
  q: Point;
  row: number;
  label: number;
  first?: number;
};
export function nearest(
  map: MapData,
  q: Point,
  verdict = false,
  finalOnly = false,
) {
  const current = labelOf(map, q);
  const ref = map.answers[current - 1];
  const graded = (v: Answer) => v?.verdict === "pass" || v?.verdict === "fail";
  if (!ref || (verdict && !graded(ref))) return null;
  const finals = finalOnly
    ? map.answers.map((a) => completion(a, map.metadata).text)
    : [];
  if (finalOnly && !finals[current - 1]) return null;
  const start = q.map((x, i) => units(raw(map.axes[i], x)));
  const span = map.axes.map(
    (a) => units(raw(a, len(a) - 1)) - units(raw(a, 0)) || 1n,
  );
  const scale = span.reduce((s, v) => s * v, 1n);
  const multipliers = span.map((s) => scale / s);
  const saved = finalOnly
    ? undefined
    : verdict
      ? map.metadata.verdict_certificate
      : map.metadata.token_certificate;
  const proof = saved?.result;
  if (
    saved &&
    proof &&
    Array.isArray(saved.anchor) &&
    dims.every((i) => seek(map.axes[i], saved.anchor[i]) === q[i])
  ) {
    if (proof.status === "unchanged")
      return {
        best: undefined,
        upper: null,
        lower: null,
        exact: true,
        recorded: true,
      };
    if (
      proof.status === "exact" &&
      Array.isArray(proof.point) &&
      Number.isInteger(proof.first_difference)
    ) {
      const witness = dims.map((i) =>
        seek(map.axes[i], proof.point![i]),
      ) as Point;
      if (witness.every((n) => n >= 0)) {
        const row = map.lookup(witness);
        const dist = dims.reduce((v, i) => {
          const x =
            (units(raw(map.axes[i], witness[i])) - start[i]) * multipliers[i];
          return x > v ? x : -x > v ? -x : v;
        }, 0n);
        const upper = Number(dist) / Number(scale);
        if (
          upper > 0 &&
          typeof proof.upper === "number" &&
          Math.abs(proof.upper - upper) < 1e-14
        )
          return {
            best: {
              distance: dist,
              q: witness,
              row,
              label: map.rows[row * 7 + 6],
              first: proof.first_difference,
            } as Nearest,
            upper,
            lower: upper,
            exact: true,
            recorded: true,
          };
      }
    }
  }
  let best: Nearest | undefined, unknown: bigint | undefined;
  // Traverse the exact same hierarchy as the WASM reader (see geometry.cpp).
  const order = new Uint32Array(map.buffer, map.offset + map.n * 28, map.n);
  const frontier =
    !verdict && !finalOnly ? map.metadata.frontier_lcp : undefined;
  const nodes = new Uint32Array(
    map.buffer,
    map.offset + map.n * 32,
    map.nodes * 10,
  );
  const distances = dims.map(() => new Map<number, bigint>());
  function distance(values: Uint32Array, base: number) {
    let result = 0n;
    for (const i of dims) {
      const x = Math.max(
        values[base + i * 2],
        Math.min(q[i], values[base + i * 2 + 1] - 1),
      );
      if (x === q[i]) continue;
      let diff = distances[i].get(x);
      if (diff === undefined) {
        diff = (units(raw(map.axes[i], x)) - start[i]) * multipliers[i];
        if (diff < 0n) diff = -diff;
        if (distances[i].size < 32768) distances[i].set(x, diff);
      }
      if (diff > result) result = diff;
    }
    return result;
  }
  const pending: [number, bigint][] = [[0, 0n]];
  while (pending.length) {
    const [node, bound] = pending.pop()!;
    if (best && bound > best.distance) continue;
    const k = 10 * node;
    const left = nodes[k + 8],
      right = nodes[k + 9];
    if (left) {
      const a = distance(nodes, left * 10),
        b = distance(nodes, right * 10);
      if (a <= b) pending.push([right, b], [left, a]);
      else pending.push([left, a], [right, b]);
      continue;
    }
    for (let j = nodes[k + 6]; j < nodes[k + 7]; j++) {
      const row = order[j];
      const label = map.rows[row * 7 + 6],
        answer = map.answers[label - 1];
      if (label === current || (verdict && ref.verdict === answer?.verdict))
        continue;
      if (finalOnly && finals[label - 1] === finals[current - 1]) continue;
      const dist = distance(map.rows, row * 7);
      if (
        (!answer && !frontier) ||
        (verdict && !graded(answer)) ||
        (finalOnly && !finals[label - 1])
      ) {
        if (unknown === undefined || dist < unknown) unknown = dist;
      } else if (!best || dist <= best.distance) {
        const point = pointIn(map.rows, row, q);
        const earlier =
          best &&
          (point[0] - best.q[0] ||
            point[1] - best.q[1] ||
            point[2] - best.q[2]);
        if (
          !best ||
          dist < best.distance ||
          (earlier !== undefined && earlier < 0)
        )
          best = { distance: dist, q: point, row, label };
      }
    }
  }
  if (frontier && best && !best.label) {
    let left = 0,
      right = frontier.length;
    while (left < right) {
      const mid = (left + right) >>> 1;
      if (frontier[mid][1] <= best.row) left = mid + 1;
      else right = mid;
    }
    const [, , reference, common] = frontier[left];
    const fork = firstDifference(ref, map.answers[reference - 1]);
    best.first = fork < 0 ? common : Math.min(common, fork);
  }
  const exact = unknown === undefined || (best && best.distance <= unknown);
  const upper = best ? Number(best.distance) / Number(scale) : null;
  const lower = exact
    ? upper
    : unknown === undefined
      ? null
      : Number(unknown) / Number(scale);
  return { best, upper, lower, exact: !!exact };
}

type Native = {
  base: () => number;
  index: (n: number) => number;
  restore: (n: number) => void;
  lookup: (t: number, p: number, m: number) => number;
  memory: WebAssembly.Memory;
};
export async function native() {
  const compiled = await WebAssembly.instantiate(
    Uint8Array.from(atob(binary), (c) => c.charCodeAt(0)),
    {},
  );
  return compiled.instance.exports as unknown as Native;
}
export async function hydrate(raw: Parsed, name: string): Promise<MapData> {
  const wasm = await native();
  const needed = raw.buffer.byteLength - wasm.memory.buffer.byteLength;
  if (needed > 0) wasm.memory.grow(Math.ceil(needed / 65536));
  new Uint8Array(wasm.memory.buffer).set(new Uint8Array(raw.buffer));
  wasm.restore(raw.n);
  const rows = new Uint32Array(wasm.memory.buffer, raw.offset, raw.n * 7);
  return {
    ...raw,
    buffer: wasm.memory.buffer,
    rows,
    lookup: (q) => wasm.lookup(...q),
    name,
  };
}
export function compatible(a: MapData, b: MapData) {
  return JSON.stringify(a.axes) === JSON.stringify(b.axes);
}
