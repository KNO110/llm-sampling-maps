import {
  type MapData,
  type Point,
  dims,
  edge,
  pointIn,
  firstDifference,
  labelOf,
  len,
  completion,
  at,
  number,
} from "./data";

export const modes = [
  "Answers",
  "Correctness",
  "Stability",
  "First divergence",
  "Length",
  "Termination",
  "Thinking",
  "Coverage",
  "Comparison",
] as const;
export type Mode = (typeof modes)[number];
export const palette = [
  "#3379dd",
  "#1db4a0",
  "#f1a643",
  "#e86b56",
  "#63bfdc",
  "#447e8f",
  "#a6c45f",
  "#c9749a",
  "#3a9dce",
  "#d68640",
  "#62c493",
  "#3a5fac",
];
export const grey = "#b4c0cd";
const muted = "#e1e6ee";
export const valid = "#159d85",
  bad = "#df7259",
  focus = "#2b72dc";
export type ComparisonField = "Token IDs" | "Final text" | "Verdict";
export function sameVocabulary(a: MapData, b: MapData) {
  const first = a.metadata.profile,
    second = b.metadata.profile;
  return (
    (!!first?.model_sha256 && first.model_sha256 === second?.model_sha256) ||
    (first?.backend === "synthetic" && second?.backend === "synthetic")
  );
}
export function sameGrader(a: MapData, b: MapData) {
  return (
    !!a.metadata.checker &&
    JSON.stringify(a.metadata.checker) === JSON.stringify(b.metadata.checker)
  );
}
export function compareColors(a: MapData, b: MapData, field: ComparisonField) {
  const seen = new Map<string, string>();
  const finalA =
    field === "Final text"
      ? a.answers.map((z) => completion(z, a.metadata).text)
      : [];
  const finalB =
    field === "Final text"
      ? b.answers.map((z) => completion(z, b.metadata).text)
      : [];
  return (left: number, right: number) => {
    if (!left || !right) return grey;
    const key = left + "/" + right,
      cache = seen.get(key);
    if (cache) return cache;
    const first = a.answers[left - 1],
      second = b.answers[right - 1];
    let color: string;
    if (field === "Token IDs")
      color = firstDifference(first, second) < 0 ? valid : bad;
    else if (field === "Final text") {
      const x = finalA[left - 1],
        y = finalB[right - 1];
      color = !x || !y ? grey : x === y ? valid : bad;
    } else {
      const x = first.verdict,
        y = second.verdict;
      color =
        (x === "pass" || x === "fail") && (y === "pass" || y === "fail")
          ? x === y
            ? focus
            : y === "pass"
              ? valid
              : bad
          : grey;
    }
    if (seen.size < 65536) seen.set(key, color);
    return color;
  };
}
export const id = (label: number) =>
  label ? "#" + String(label).padStart(3, "0") : "Unknown";
export function colorTable(
  map: MapData,
  mode: Mode,
  selected: number,
  ordered: number[],
) {
  const ref = map.answers[selected - 1];
  const maxLen = map.answers.reduce((n, a) => Math.max(n, a.ids.length), 1);
  const ranks = new Map(ordered.map((n, i) => [n, i]));
  return [
    grey,
    ...map.answers.map((a, i) => {
      const seq = i + 1;
      switch (mode) {
        case "Correctness":
          return a.verdict === "pass"
            ? valid
            : a.verdict === "fail"
              ? bad
              : grey;
        case "Stability":
          return selected === seq ? focus : muted;
        case "First divergence": {
          if (!ref) return grey;
          const pos = firstDifference(a, ref);
          return pos < 0 ? valid : heat(pos / ref.ids.length);
        }
        case "Length":
          return heat(a.ids.length / maxLen);
        case "Termination":
          return a.stop === "eog" ? valid : "#ec993b";
        case "Thinking": {
          const s = completion(a, map.metadata).state;
          return s === "Active"
            ? valid
            : s === "Empty"
              ? "#ec993b"
              : s === "Unfinished"
                ? bad
                : grey;
        }
        case "Coverage":
          return focus;
        default: {
          const n = ranks.get(seq) ?? 0;
          return n < palette.length
            ? palette[n]
            : `hsl(${(n * 137.508) % 360},54%,${47 + 10 * (n % 3)}%)`;
        }
      }
    }),
  ];
}
function heat(t: number) {
  return `hsl(${194 + 31 * t},${68 + t * 13}%,${83 - t * 50}%)`;
}
export type Piece = {
  low: Point;
  high: Point;
  row: number;
  color: string;
  label: number;
  ordinalLow?: Point;
  ordinalHigh?: Point;
};
export type Plot = {
  map: MapData;
  q: Point;
  selected: number;
  colors: string[];
  ordinal: boolean;
  isolated: boolean;
  clip: boolean[];
  mode: Mode;
  other?: MapData;
  comparison: ComparisonField;
};

export function pointTip(plot: Plot, point: Point) {
  const { map, other } = plot;
  const label = labelOf(map, point);
  const a = map.answers[label - 1];
  const summary = a
    ? [id(label), a.verdict, a.ids.length.toLocaleString("en") + " tokens"]
        .filter(Boolean)
        .join("  ·  ")
    : "Unknown";
  const paired = other ? other.answers[labelOf(other, point) - 1] : undefined;
  return [
    summary,
    ...(other
      ? [
          "Compared  ·  " +
            (paired?.verdict ?? (paired ? "Unrated" : "Unknown")),
        ]
      : []),
    dims
      .map(
        (i) =>
          ["T", "Top-p", "Min-p"][i] + " " + number(at(map.axes[i], point[i])),
      )
      .join("   "),
  ].join("\n");
}
export function geometry(plot: Plot, opaque = false, slice = -1): Piece[] {
  const { map, q, clip, isolated, selected, colors, other, mode } = plot;
  const boxes: Piece[] = [];
  const overlay =
    other && mode === "Comparison"
      ? compareColors(map, other, plot.comparison)
      : undefined;
  const outer = dims.map((i) => (clip[i] ? q[i] + 1 : len(map.axes[i])));
  for (let row = 0; row < map.n; row++) {
    const base = 7 * row;
    const label = map.rows[base + 6];
    if (isolated && label !== selected) continue;
    if (
      slice >= 0 &&
      (map.rows[base + 2 * slice] > q[slice] ||
        map.rows[base + 2 * slice + 1] <= q[slice])
    )
      continue;
    // A verified partition, including unknown boxes, fills the entire clipped
    // domain. An opaque exterior can never show strictly interior boxes.
    if (
      opaque &&
      !isolated &&
      dims.every(
        (i) =>
          map.rows[base + 2 * i] > 0 && map.rows[base + 2 * i + 1] < outer[i],
      )
    )
      continue;
    const low: Point = [0, 0, 0],
      high: Point = [0, 0, 0];
    for (const i of dims) {
      low[i] = map.rows[base + 2 * i];
      high[i] = Math.min(
        map.rows[base + 2 * i + 1],
        clip[i] ? q[i] + 1 : Infinity,
      );
    }
    if (dims.some((i) => low[i] >= high[i])) continue;
    let color = colors[label];
    if (other && mode === "Comparison") {
      // Split the overlay exactly where either map changes label.
      for (const [part, alt] of intersections(other, low, high)) {
        color = overlay!(label, alt);
        boxes.push({ ...part, row, label, color });
        if (boxes.length > 1000000)
          throw new Error(
            "Comparison exceeds one million fragments. Use a smaller map.",
          );
      }
    } else boxes.push({ low, high, row, label, color });
  }
  return boxes;
}

function* intersections(other: MapData, low: Point, high: Point) {
  const stack = [{ low, high }];
  while (stack.length) {
    const part = stack.pop()!;
    const r = other.lookup(part.low) * 7;
    for (const i of dims) {
      const cut = other.rows[r + i * 2 + 1];
      if (cut >= part.high[i]) continue;
      const lo = [...part.low] as Point,
        hi = [...part.high] as Point;
      lo[i] = cut;
      part.high[i] = cut;
      stack.push({ low: lo, high: hi });
    }
    yield [part, other.rows[r + 6]] as const;
  }
}

// Count full-domain mass, including faces hidden by clipping or an opaque camera.
export function comparisonShares(
  map: MapData,
  other: MapData,
  field: ComparisonField,
) {
  if (map.n + other.n > 100000) return;
  const by = compareColors(map, other, field);
  const totals = new Map<string, number>();
  let visits = 0;
  for (let i = 0; i < map.n; i++) {
    const low = dims.map((j) => map.rows[i * 7 + j * 2]) as Point;
    const high = dims.map((j) => map.rows[i * 7 + j * 2 + 1]) as Point;
    const label = map.rows[i * 7 + 6];
    for (const [part, right] of intersections(other, low, high)) {
      if (++visits > 150000) return;
      const color = by(label, right);
      let weight = 1;
      for (const j of dims) {
        const axis = map.axes[j];
        weight *=
          edge(axis, part.high[j], !!axis.grid) -
          edge(axis, part.low[j], !!axis.grid);
      }
      totals.set(color, (totals.get(color) ?? 0) + weight);
    }
  }
  return totals;
}

export function displayBoxes(boxes: Piece[], map: MapData, ordinal: boolean) {
  return boxes.map((b) => {
    const low = dims.map((i) => edge(map.axes[i], b.low[i], ordinal)) as Point;
    const high = dims.map((i) =>
      edge(map.axes[i], b.high[i], ordinal),
    ) as Point;
    return { ...b, low, high, ordinalLow: b.low, ordinalHigh: b.high };
  });
}
export function labelWeights(map: MapData) {
  const shares = Array<number>(map.answers.length + 1).fill(0);
  const centers = Array<number>(shares.length).fill(-1);
  const mass = Array<number>(shares.length).fill(-1);
  for (let r = 0; r < map.n; r++) {
    let w = 1;
    for (const i of dims) {
      const a = map.axes[i];
      const o = r * 7 + 2 * i;
      w *= edge(a, map.rows[o + 1], !!a.grid) - edge(a, map.rows[o], !!a.grid);
    }
    const l = map.rows[r * 7 + 6];
    shares[l] += w;
    if (w > mass[l]) {
      centers[l] = r;
      mass[l] = w;
    }
  }
  const ordered = shares
    .map((_, i) => i)
    .filter((i) => i > 0)
    .sort((a, b) => shares[b] - shares[a]);
  return { ordered, shares, centers };
}
type Segment = {
  start: number;
  end: number;
  label: number;
  row: number;
  compareColor?: string;
};
export function segments(
  map: MapData,
  axis: number,
  q: Point,
  other?: MapData,
  comparison: ComparisonField = "Token IDs",
): Segment[] {
  const slices: Segment[] = [];
  for (let r = 0; r < map.n; r++) {
    const k = 7 * r;
    if (
      !dims.every(
        (i) =>
          i === axis ||
          (map.rows[k + i * 2] <= q[i] && map.rows[k + i * 2 + 1] > q[i]),
      )
    )
      continue;
    slices.push({
      start: map.rows[k + axis * 2],
      end: map.rows[k + axis * 2 + 1],
      label: map.rows[k + 6],
      row: r,
    });
  }
  slices.sort((a, b) => a.start - b.start);
  const out: typeof slices = [];
  for (const s of slices) {
    const last = out.at(-1);
    if (last && last.end === s.start && last.label === s.label)
      last.end = s.end;
    else out.push(s);
  }
  if (!other) return out;
  const overlay = segments(other, axis, q);
  const by = compareColors(map, other, comparison);
  const merged: Segment[] = [];
  let i = 0,
    j = 0;
  while (i < out.length && j < overlay.length) {
    const a = out[i],
      b = overlay[j];
    const compareColor = by(a.label, b.label);
    merged.push({
      ...a,
      start: Math.max(a.start, b.start),
      end: Math.min(a.end, b.end),
      compareColor,
    });
    if (a.end <= b.end) i++;
    if (b.end <= a.end) j++;
  }
  return merged;
}
export function locate(box: Piece, idx: Point, map: MapData): Point {
  if (box.ordinalLow && box.ordinalHigh) {
    return dims.map((i) =>
      Math.max(box.ordinalLow![i], Math.min(box.ordinalHigh![i] - 1, idx[i])),
    ) as Point;
  }
  return pointIn(map.rows, box.row, idx);
}
export function samePoint(a: Point, b: Point) {
  return a.every((v, i) => v === b[i]);
}
