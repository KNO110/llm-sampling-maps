import { X } from "lucide-react";
import {
  type Axis,
  type MapData,
  type Point,
  at,
  coord,
  dims,
  firstDifference,
  labelOf,
  len,
  names,
  number,
  ratio,
  raw,
  seek,
} from "./data";
import { id } from "./plot";

export type Boundary = {
  ref: Point;
  alt: Point;
  axes: Axis[];
  start: Point;
  fixed: number;
  kind: number;
  exact: boolean;
  upper: number;
  first: number;
};

export const kinds = ["Token sequence", "Verdict", "Final text"];
export function distancePercent(v: number) {
  if (v === 0) return "0%";
  return String(+(v * 100).toPrecision(6)) + "%";
}

export function zoomBoundary(
  map: MapData,
  ref: Point,
  alt: Point,
  kind: number,
  exact: boolean,
  upper: number,
): Boundary {
  const change = dims.map((i) =>
    Math.abs(ratio(map.axes[i], ref[i]) - ratio(map.axes[i], alt[i])),
  );
  let fixed = change.indexOf(Math.min(...change));
  const flat = map.axes.findIndex((a) => len(a) === 1);
  if (flat >= 0) fixed = flat;
  const start: Point = [0, 0, 0];
  const axes = map.axes.map((a, i): Axis => {
    const low = Math.min(ref[i], alt[i]);
    const high = Math.max(ref[i], alt[i]);
    const d = at(a, high) - at(a, low);
    const padding = d ? d * 0.55 : (at(a, len(a) - 1) - at(a, 0)) * upper;
    const left = Math.max(
      0,
      Math.min(low - 2, seek(a, Math.max(0, at(a, low) - padding), true)),
    );
    const right = Math.min(
      len(a) - 1,
      Math.max(high + 2, seek(a, at(a, high) + padding, true)),
    );
    start[i] = left;
    if (a.grid) return { grid: a.grid.slice(left, right + 1) };
    return { range: [raw(a, left), raw(a, right)] };
  });
  const first = firstDifference(
    map.answers[labelOf(map, ref) - 1],
    map.answers[labelOf(map, alt) - 1],
  );
  return { ref, alt, axes, start, fixed, kind, exact, upper, first };
}

export function inside(b: Boundary, q: Point) {
  return dims.every(
    (i) =>
      i === b.fixed ||
      (q[i] >= b.start[i] && q[i] < b.start[i] + len(b.axes[i])),
  );
}

export function BoundaryBar({
  entry,
  map,
  q,
  choose,
  close,
}: {
  entry: Boundary;
  map: MapData;
  q: Point;
  choose: (p: Point) => void;
  close: () => void;
}) {
  const { ref, alt, kind, first, upper, exact } = entry;
  const axisChanges = dims.filter((i) => ref[i] !== alt[i]);
  const points: { name: string; pos: Point }[] = [
    { name: "A · Reference", pos: ref },
    { name: "B · Change", pos: alt },
  ];
  if (axisChanges.length > 1) {
    for (const i of axisChanges) {
      const pos = [...ref] as Point;
      pos[i] = alt[i];
      points.push({ name: (i === 0 ? "T" : names[i]) + " only", pos });
    }
  }
  return (
    <section className="boundary" aria-label="Boundary inspection">
      <div className="boundary-head">
        <strong>{kinds[kind]} change</strong>
        <span>
          {exact ? "Distance" : "Upper bound"} <b>{distancePercent(upper)}</b>
        </span>
        <span>
          First difference <b>{first}</b>
        </span>
        <button className="icon" title="Return to full slice" onClick={close}>
          <X size={15} />
        </button>
      </div>
      <div className="boundary-probes">
        {points.map(({ name, pos }) => {
          const label = labelOf(map, pos);
          const grade = map.answers[label - 1]?.verdict;
          const text = grade === "pass" || grade === "fail" ? grade : id(label);
          return (
            <button
              key={name}
              aria-pressed={dims.every((i) => q[i] === pos[i])}
              title={coord(map, pos).map(number).join(" / ")}
              onClick={() => choose(pos)}
            >
              {name}
              <span
                className={
                  grade === "pass" || grade === "fail" ? grade : "neutral"
                }
              >
                {text}
              </span>
            </button>
          );
        })}
      </div>
    </section>
  );
}
