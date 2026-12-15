import { useMemo } from "react";
import {
  type Plot,
  id,
  valid,
  bad,
  grey,
  focus,
  comparisonShares,
} from "./plot";
import { answerText } from "./data";
import { distancePercent } from "./Boundary";
import { pct, format, gradeOf, gradeHint, stopHint, asText } from "./format";

const meaning: Record<string, string> = {
  ...gradeHint,
  EOG: stopHint.eog,
  "Token limit": stopHint.limit,
  Computed: "A model output was recorded for these settings",
  Unknown: "These settings have no recorded output",
};
export function Legend({
  plot,
  ordered,
  shares,
  select,
}: {
  plot: Plot;
  ordered: number[];
  shares: number[];
  select: (id: number) => void;
}) {
  const { mode, colors, map } = plot;
  const breakdown = useMemo(
    () =>
      mode === "Comparison" && plot.other
        ? comparisonShares(map, plot.other, plot.comparison)
        : undefined,
    [mode, map, plot.other, plot.comparison],
  );
  if (mode === "Answers") {
    const top = ordered.slice(0, 5);
    if (plot.selected && !top.includes(plot.selected))
      top.splice(4, 1, plot.selected);
    return (
      <div className="legend" aria-label="Largest answers by share">
        {top.map((i) => (
          <button
            key={i}
            aria-pressed={i === plot.selected}
            title={
              asText(answerText(map.answers[i - 1], map.metadata)).slice(
                0,
                140,
              ) +
              " · " +
              pct(shares[i])
            }
            onClick={() => select(i)}
          >
            <i className="dot" style={{ background: colors[i] }} />
            {id(i)}
          </button>
        ))}
        {ordered.length > 5 && <span>+{format(ordered.length - 5)}</span>}
        {map.counts[0] > 0n && (
          <span>
            <i className="dot" style={{ background: grey }} />
            Unknown
          </span>
        )}
      </div>
    );
  }
  if (mode === "Correctness" || mode === "Termination" || mode === "Coverage") {
    const groups = new Map<
      string,
      { color: string; weight: number; top: number }
    >();
    for (const i of ordered) {
      const a = map.answers[i - 1];
      const key =
        mode === "Correctness"
          ? gradeOf(a)
          : mode === "Coverage"
            ? "Computed"
            : a.stop === "eog"
              ? "EOG"
              : "Token limit";
      const entry = groups.get(key) ?? { color: colors[i], weight: 0, top: i };
      entry.weight += shares[i];
      groups.set(key, entry);
    }
    if (map.counts[0] > 0n)
      groups.set("Unknown", { color: grey, weight: shares[0], top: 0 });
    return (
      <div
        className="legend measured-legend"
        aria-label="Share of the full map"
      >
        {[
          "Pass",
          "Fail",
          "Unrated",
          "EOG",
          "Token limit",
          "Computed",
          "Unknown",
        ].map((key) => {
          const row = groups.get(key);
          if (!row) return null;
          return (
            <button
              key={key}
              disabled={!row.top}
              title={
                meaning[key] +
                (row.top
                  ? ". Go to the largest matching answer · " +
                    distancePercent(row.weight)
                  : "")
              }
              onClick={() => select(row.top)}
            >
              <i className="dot" style={{ background: row.color }} />
              {key} <strong>{pct(row.weight)}</strong>
            </button>
          );
        })}
      </div>
    );
  }
  const items: Record<string, [string, string][]> = {
    Thinking: [
      ["Active", valid],
      ["Empty", "#ec993b"],
      ["Unfinished", bad],
      ["Absent", grey],
    ],
    Stability: [
      ["Same sequence", focus],
      ["Different", "#e1e6ee"],
    ],
    Comparison:
      plot.comparison === "Verdict"
        ? [
            ["Same verdict", focus],
            ["Fail → Pass", valid],
            ["Pass → Fail", bad],
            ["Unknown", grey],
          ]
        : [
            [
              plot.comparison === "Token IDs"
                ? "Same tokens"
                : "Same final text",
              valid,
            ],
            ["Different", bad],
            ["Unknown", grey],
          ],
  };
  if (mode === "First divergence" || mode === "Length")
    return (
      <div className="legend">
        {" "}
        {mode === "Length" ? "Short" : "Early"}
        <div className="gradient" />
        {mode === "Length" ? "Long" : "Late"}
        {mode === "First divergence" && (
          <span>
            <i className="dot" style={{ background: valid }} />
            Same
          </span>
        )}
      </div>
    );
  const rows = items[mode];
  return (
    <div className="legend">
      {rows.map(([t, c]) => (
        <span
          key={t}
          title={breakdown ? "Numeric share across the full domain" : undefined}
        >
          <i className="dot" style={{ background: c }} />
          {t}
          {breakdown && <strong>{pct(breakdown.get(c) ?? 0)}</strong>}
        </span>
      ))}
    </div>
  );
}
