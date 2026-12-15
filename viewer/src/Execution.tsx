import { useMemo, useState } from "react";
import type { Answer, Meta } from "./data";

const number = (n: number) =>
  n.toLocaleString("en-US", { maximumFractionDigits: 2 });

function measured(meta: Meta) {
  const values = meta.stats?.depths;
  if (!values || typeof values !== "object" || Array.isArray(values)) return;
  const n = Object.keys(values).length;
  if (!n || n > 1048576) return;
  let peak = 0;
  let total = 0;
  let peakAt = 0;
  const widths: number[] = [];
  for (let i = 0; i < n; ++i) {
    const w = values[i];
    if (!Number.isSafeInteger(w) || w < 1) return;
    if (w > peak) {
      peak = w;
      peakAt = i;
    }
    total += w;
    widths.push(w);
  }
  if (
    !Number.isSafeInteger(total) ||
    total !== meta.stats?.nodes ||
    widths[0] !== 1
  )
    return;
  // Preserve single-depth spikes when more than one depth maps to a pixel.
  const bins = Math.min(640, n);
  const data = new Array<number>(bins).fill(0);
  for (let i = 0; i < n; ++i) {
    const b = Math.floor((i * bins) / n);
    data[b] = Math.max(data[b], widths[i]);
  }
  const lines = data
    .map(
      (w, j) =>
        `V${(100 - (100 * w) / peak).toFixed(3)}H${(((j + 1) * 640) / bins).toFixed(3)}`,
    )
    .join("");
  return { widths, peak, total, peakAt, lines: "M0 100" + lines + "V100Z" };
}

function seconds(value: unknown) {
  return typeof value === "number" && Number.isFinite(value) && value >= 0
    ? number(value) + " s"
    : "—";
}

export function timingPairs(meta: Meta) {
  const m = meta.measurement;
  if (
    !m ||
    typeof m.compared_prefixes !== "number" ||
    m.compared_prefixes !== meta.stats?.nodes ||
    typeof m.ordered_tree !== "string" ||
    !/^[0-9a-f]{64}$/.test(m.ordered_tree)
  )
    return null;
  const checked = (a: unknown): a is number =>
    typeof a === "number" && Number.isFinite(a) && a > 0;
  if (
    !checked(m.reference_time) ||
    !checked(m.map_s) ||
    !checked(m.reference_total) ||
    !checked(m.total_s)
  )
    return null;
  const pairs = [
    ["Build and save", m.reference_time, m.map_s],
    ["With setup and reload", m.reference_total, m.total_s],
  ] as const;
  return pairs.every(([, a, b]) => Number.isFinite(a / b))
    ? { pairs, prefixes: m.compared_prefixes }
    : null;
}

function Measurement({ meta }: { meta: Meta }) {
  const timing = timingPairs(meta);
  if (!timing) return null;
  const { pairs, prefixes } = timing;
  return (
    <section className="exec-comparison" aria-label="Recorded comparison">
      <h4>Recorded comparison</h4>
      <table>
        <thead>
          <tr>
            <th>Scope</th>
            <th>Single sequence</th>
            <th>Trial</th>
            <th>Ratio</th>
          </tr>
        </thead>
        <tbody>
          {pairs.map(([label, baseline, trial]) => (
            <tr key={label}>
              <th scope="row">{label}</th>
              <td>{seconds(baseline)}</td>
              <td>{seconds(trial)}</td>
              <td>{(baseline / trial).toFixed(2)}×</td>
            </tr>
          ))}
        </tbody>
      </table>
      <small>
        Matched prefixes reported by the producer · {number(prefixes)}
      </small>
    </section>
  );
}

export function Execution({
  meta,
  partial,
  answers,
}: {
  meta: Meta;
  partial: boolean;
  answers: Answer[];
}) {
  const series = useMemo(() => measured(meta), [meta]);
  const width = meta.profile?.stream_width;
  const actual =
    typeof width === "number" &&
    Number.isSafeInteger(width) &&
    width >= 1 &&
    width <= 64
      ? width
      : null;
  const [cap, setCap] = useState(actual ?? 8);
  const capped = useMemo(
    () => answers.filter((a) => a.stop === "limit").length,
    [answers],
  );
  const [cursor, setCursor] = useState<number>();
  const rounds = useMemo(
    () => series?.widths.reduce((sum, w) => sum + Math.ceil(w / cap), 0) || 0,
    [series, cap],
  );
  if (!series) return null;
  const { widths, peak, total, peakAt, lines } = series;
  const d = Math.min(cursor ?? peakAt, widths.length - 1);
  const x = ((d + 0.5) * 100) / widths.length;
  const engine = meta.stats?.last_backend;
  const calls = engine?.replayed_tokens;
  const lanes = meta.profile?.parallel;
  const memory = engine?.peak_device_bytes;
  const forwards = engine?.decode_calls;
  const settings = [
    typeof lanes === "number" && Number.isSafeInteger(lanes) && lanes > 0
      ? `${number(lanes)} ${lanes === 1 ? "lane" : "lanes"}`
      : null,
    actual ? `up to ${number(actual)} rows per forward` : null,
    typeof forwards === "number" &&
    Number.isSafeInteger(forwards) &&
    forwards >= 0
      ? `${number(forwards)} decode calls`
      : null,
    typeof memory === "number" && Number.isSafeInteger(memory) && memory > 0
      ? `${number(memory / 2 ** 30)} GiB peak GPU memory`
      : null,
  ].filter(Boolean);
  function inspectDepth(e: React.PointerEvent<HTMLDivElement>) {
    const r = e.currentTarget.getBoundingClientRect();
    const depth = Math.floor(
      ((e.clientX - r.left) * widths.length) / Math.max(1, r.width),
    );
    setCursor(Math.max(0, Math.min(widths.length - 1, depth)));
  }
  const hasCalls =
    typeof calls === "number" && Number.isSafeInteger(calls) && calls >= 0;
  return (
    <section className="execution" aria-label="Prefix profile">
      {Boolean(meta.window) && (
        <p className="exec-origin">
          This window was extracted from a larger map. The profile describes its
          parent run.
        </p>
      )}
      {!meta.window && Boolean(meta.source_domain) && (
        <p className="exec-origin">
          This profile includes offline reuse of recorded model scores.
        </p>
      )}
      <div className="execution-facts">
        <div>
          <small>Visited prefixes</small>
          <strong>{number(total)}</strong>
        </div>
        <div>
          <small>Peak width</small>
          <strong>{number(peak)}</strong>
        </div>
        <div>
          <small>Traversal time</small>
          <strong>{seconds(meta.stats?.seconds)}</strong>
        </div>
        {hasCalls && (
          <div>
            <small>Replayed tokens</small>
            <strong>{number(calls)}</strong>
          </div>
        )}
      </div>
      {meta.measurement && (
        <div className="exec-record" aria-label="Measured workload">
          <strong>
            {number(answers.length)} distinct answers ·{" "}
            {number(answers.length - capped)} EOG ·{" "}
            <span className={capped ? "exec-capped" : ""}>
              {number(capped)} at token limit
            </span>
          </strong>
          {settings.length > 0 && <span>{settings.join(" · ")}</span>}
        </div>
      )}
      <div className="between">
        <h4>Prefixes by depth</h4>
        <output aria-live="polite">
          Depth {number(d)} · {number(widths[d])}{" "}
          {widths[d] === 1 ? "prefix" : "prefixes"}
        </output>
      </div>
      <div className="exec-chart">
        <span className="axis-y">{number(peak)}</span>
        <span className="axis-y base">0</span>
        <div
          className="exec-plot"
          role="slider"
          aria-label="Inspect prefix depth"
          aria-valuemin={0}
          aria-valuemax={widths.length - 1}
          aria-valuenow={d}
          aria-valuetext={`Depth ${d}, ${widths[d]} prefixes`}
          tabIndex={0}
          onKeyDown={(e) => {
            const step = e.shiftKey
              ? Math.max(1, Math.floor(widths.length / 50))
              : 1;
            const next =
              e.key === "Home"
                ? 0
                : e.key === "End"
                  ? widths.length - 1
                  : e.key === "ArrowLeft" || e.key === "ArrowDown"
                    ? d - step
                    : e.key === "ArrowRight" || e.key === "ArrowUp"
                      ? d + step
                      : null;
            if (next !== null) {
              e.preventDefault();
              setCursor(Math.max(0, Math.min(next, widths.length - 1)));
            }
          }}
          onPointerMove={inspectDepth}
          onPointerDown={inspectDepth}
        >
          <svg
            viewBox="0 0 640 100"
            preserveAspectRatio="none"
            aria-hidden="true"
          >
            <path
              d="M0 25H640 M0 50H640 M0 75H640"
              fill="none"
              stroke="#E3EAF1"
              vectorEffect="non-scaling-stroke"
            />
            <path
              d={lines}
              fill="#cae1ff"
              stroke="#256ccb"
              strokeWidth="1.25"
              vectorEffect="non-scaling-stroke"
            />
            {cap <= peak && (
              <line
                x1="0"
                x2="640"
                y1={100 - (100 * cap) / peak}
                y2={100 - (100 * cap) / peak}
                stroke="#98601b"
                strokeDasharray="4 3"
                vectorEffect="non-scaling-stroke"
              />
            )}
          </svg>
          <span className="exec-line" style={{ left: x + "%" }} />
          <span
            className="exec-point"
            style={{ left: x + "%", bottom: (100 * widths[d]) / peak + "%" }}
          />
        </div>
        <div className="exec-scale">
          <span>0</span>
          <span>Generated tokens</span>
          <span>{number(widths.length - 1)}</span>
        </div>
      </div>
      <div className="exec-planner">
        <label>
          Batch capacity
          <select value={cap} onChange={(e) => setCap(+e.target.value)}>
            {Array.from(new Set([1, 2, 4, 8, 12, 16, 24, 32, 64, actual ?? 8]))
              .sort((a, b) => a - b)
              .map((w) => (
                <option key={w} value={w}>
                  {w}
                </option>
              ))}
          </select>
        </label>
        <div>
          <small>Level-order rounds</small>
          <strong data-testid="rounds">{number(rounds)}</strong>
        </div>
        <div>
          <small>Prefixes per round</small>
          <strong>{number(total / rounds)}</strong>
        </div>
      </div>
      <p>
        {partial && "Partial coverage. "}The estimate groups visited prefixes at
        each depth. Actual time also depends on replay and batch cost.
        {hasCalls &&
          (meta.stats?.attempts ?? 1) > 1 &&
          " Replay counts cover the latest attempt."}
        {widths.length > 640 &&
          " The chart preserves peak widths. The cursor reads individual depths."}
      </p>
      {!partial && <Measurement meta={meta} />}
    </section>
  );
}
