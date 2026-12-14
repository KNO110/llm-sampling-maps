import { binary } from "./geometry.generated";

export type Axis = { range?: [number, number]; grid?: number[] };
export type Point = [number, number, number];
export type Answer = {
  ids: number[];
  text: string;
  stop: "eog" | "limit";
  verdict?: "pass" | "fail" | "ungraded" | "error" | "timeout" | null;
};
export type Meta = {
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
    source?: { id?: string };
  };
  example?: { alias: string; question: string; task: string; target?: number };
  prompt_sha256?: string;
  stats?: { nodes?: number; seconds?: number; reason?: string };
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
export function number(v: number) {
  for (let n = 1; n < 10; n++) {
    const s = String(+v.toPrecision(n));
    if (bits(+s) === bits(v)) return s;
  }
  return String(v);
}
export function seek(a: Axis, x: number, snap = false) {
  if (!Number.isFinite(x) || x < 0) return -1;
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
export function anchor(axes: Axis[]): Point {
  return dims.map((i) => seek(axes[i], [1, 0.95, 0.05][i], true)) as Point;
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
type Nearest = { distance: bigint; q: Point; row: number; label: number };
export function nearest(map: MapData, q: Point, verdict = false) {
  const current = labelOf(map, q);
  const ref = map.answers[current - 1];
  const graded = (v: Answer) => v?.verdict === "pass" || v?.verdict === "fail";
  if (!ref || (verdict && !graded(ref))) return null;
  const start = q.map((x, i) => units(raw(map.axes[i], x)));
  const span = map.axes.map(
    (a) => units(raw(a, len(a) - 1)) - units(raw(a, 0)) || 1n,
  );
  const scale = span.reduce((s, v) => s * v, 1n);
  const multipliers = span.map((s) => scale / s);
  let best: Nearest | undefined, unknown: bigint | undefined;
  for (let row = 0; row < map.n; row++) {
    const label = map.rows[row * 7 + 6],
      answer = map.answers[label - 1];
    if (label === current || (verdict && ref.verdict === answer?.verdict))
      continue;
    const point = pointIn(map.rows, row, q);
    let dist = 0n;
    for (const i of dims) {
      const diff =
        (units(raw(map.axes[i], point[i])) - start[i]) * multipliers[i];
      if (diff > dist) dist = diff;
      if (-diff > dist) dist = -diff;
    }
    if (!answer || (verdict && !graded(answer))) {
      if (unknown === undefined || dist < unknown) unknown = dist;
    } else if (!best || dist < best.distance)
      best = { distance: dist, q: point, row, label };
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
