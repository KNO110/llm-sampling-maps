import { useEffect, useState } from "react";
import {
  ArrowRight,
  ArrowUpRight,
  Check,
  ChevronRight,
  Layers,
} from "lucide-react";
import { displayName } from "./catalog";
import { Dialog } from "./Navigation";
import { type MapData, type Answer, anchor, labelOf } from "./data";
import { valid, bad, grey, id } from "./plot";

export type Story = {
  files: string[];
  title: string;
  task: string;
  detail: string;
  action: string;
  view:
    | "boundary"
    | "answers"
    | "length"
    | "timing"
    | "compare"
    | "thinking"
    | "all";
};
const stories: Story[] = [
  {
    files: ["power", "power-fast"],
    title: "Two errors a grid missed",
    task: "HumanEval 76",
    detail:
      "All 27 grid points passed. Two programs fail between those points. Change temperature and min-p together to reach the closest failure.",
    action: "Inspect the failure",
    view: "boundary",
  },
  {
    files: ["joint-change"],
    title: "An exact boundary on a partial map",
    task: "HumanEval 129",
    detail:
      "Changing temperature or top-p alone still passes at these values. Change both and the program fails. The unresolved regions are too far away to hide a closer failure.",
    action: "Compare the four points",
    view: "boundary",
  },
  {
    files: ["rotation"],
    title: "A change after 4,344 tokens",
    task: "HumanEval 154",
    detail:
      "Six programs pass. One fails. The first 4,344 token IDs match at the reference and the closest failing point. Try stepping the temperature up once at point B.",
    action: "Inspect the boundary",
    view: "boundary",
  },
  {
    files: ["schedule", "schedule-plain"],
    title: "Thinking on and off",
    task: "Job scheduling",
    detail:
      "With thinking enabled, 17 of 27 settings pass and two have no verdict. With thinking disabled, all 27 fail. The seed and grid stay fixed.",
    action: "Compare verdicts",
    view: "thinking",
  },
  {
    files: ["primes-71", "primes-137"],
    title: "Same settings, different seed",
    task: "HumanEval 96",
    detail:
      "Every point has the same result within each map. Seed 71 fails the tests and seed 137 passes. Local stability says nothing about a different seed.",
    action: "Compare seeds",
    view: "compare",
  },
  {
    files: ["ledger"],
    title: "Two long, incorrect answers",
    task: "Versioned ledger",
    detail:
      "Both programs reached the end of generation. They first differ at token index 2,248 and both fail the tests. Select a bar to inspect its output.",
    action: "View response lengths",
    view: "length",
  },
  {
    files: ["decode-fast"],
    title: "One tree, two execution times",
    task: "HumanEval 38",
    detail:
      "On one RTX 4090, building this map took 579.41 s with a single sequence and 89.64 s with batched decoding. All 81,185 recorded candidate lists matched bit for bit.",
    action: "Show measured times",
    view: "timing",
  },
  {
    files: ["ratio-71", "ratio-42"],
    title: "From 540 to 126",
    task: "Water tank",
    detail:
      "A tank is 30% full with 54 liters. It needs another 126 liters. The model answers 540 at the starting point. Select the verdict distance to find where it answers correctly.",
    action: "Open the map",
    view: "answers",
  },
];

const format = (n: number) => n.toLocaleString("en");
function byVerdict(a: Answer) {
  return a.verdict === "pass" ? valid : a.verdict === "fail" ? bad : grey;
}

export function Examples({
  files,
  load,
  choose,
  close,
}: {
  files: File[];
  load: (f: File) => Promise<MapData>;
  choose: (story: Story, data: MapData[], label?: number) => void;
  close: () => void;
}) {
  const [index, select] = useState(0);
  const [result, store] = useState<{ index: number; maps: MapData[] }>();
  const [error, setError] = useState("");
  const story = stories[index];
  useEffect(() => {
    let active = true;
    setError("");
    Promise.all(
      story.files.map((name) => {
        const file = files.find((f) => f.name === name + ".lsmap");
        return file
          ? load(file)
          : Promise.reject(Error("Missing example file."));
      }),
    )
      .then((maps) => {
        if (active) store({ index, maps });
      })
      .catch((e) => {
        if (active) setError(e.message);
      });
    return () => {
      active = false;
    };
  }, [files, load, index, story]);
  const data = result?.index === index ? result.maps : undefined;
  const map = data?.[0];
  const paired = story.view === "compare" || story.view === "thinking";
  const bars = map
    ? paired && data
      ? data.map((m, i) => {
          const label = labelOf(m, anchor(m.axes, m.metadata.anchor));
          return {
            label,
            item: m.answers[label - 1],
            name:
              story.view === "thinking"
                ? i
                  ? "Off"
                  : "On"
                : "Seed " + m.metadata.seed,
          };
        })
      : map.answers
          .map((item, k) => ({ item, label: k + 1, name: id(k + 1) }))
          .sort((a, b) => a.item.ids.length - b.item.ids.length)
    : [];
  const peak = Math.max(1, ...bars.map((r) => r.item.ids.length));
  return (
    <Dialog
      title="Recorded examples"
      className="examples-dialog"
      closeLabel="Close examples"
      close={close}
    >
      <div className="example-grid">
        <nav aria-label="Example tasks">
          {stories.map((s, i) => (
            <button
              key={i}
              aria-pressed={i === index}
              onClick={() => select(i)}
            >
              <span className="example-no">
                {String(i + 1).padStart(2, "0")}
              </span>
              <span>
                {s.title}
                <small>{s.task}</small>
              </span>
              <ChevronRight size={14} />
            </button>
          ))}
        </nav>
        <section className="example-detail" aria-live="polite">
          {error ? (
            <p role="alert">{error}</p>
          ) : !map || !data ? (
            <p>Reading measurements…</p>
          ) : (
            <>
              <div className="example-meta">
                <Layers size={15} />
                {displayName(map.metadata.example!.alias)}
                <i />
                {map.metadata.mode === "fast" ? "Fast" : "Strict"}
                <i />
                {map.counts[0] ? "Partial" : "Complete"}
              </div>
              <h4>{story.title}</h4>
              <p>{story.detail}</p>
              <div className="example-chart">
                <div className="between">
                  <strong>
                    {paired ? "Tokens at the reference" : "Tokens per response"}
                  </strong>
                  <span>
                    {paired ? "Two runs" : format(bars.length) + " responses"}
                  </span>
                </div>
                <div
                  className="example-bars"
                  role="group"
                  aria-label="Recorded response lengths"
                >
                  {bars.map(({ label, item, name }, i) => {
                    const title =
                      name +
                      " · " +
                      format(item.ids.length) +
                      " tokens · " +
                      (item.verdict || "unrated");
                    return (
                      <button
                        key={i}
                        title={title}
                        aria-label={title}
                        style={
                          {
                            "--height": (100 * item.ids.length) / peak + "%",
                            "--ink": byVerdict(item),
                          } as React.CSSProperties
                        }
                        onClick={() =>
                          choose(
                            {
                              ...story,
                              view: "length",
                              files: paired ? [story.files[i]] : story.files,
                            },
                            paired ? [data[i]] : data,
                            label,
                          )
                        }
                      >
                        {bars.length <= 12 && (
                          <span>{format(item.ids.length)}</span>
                        )}
                        <i />
                        {bars.length <= 4 && <small>{name}</small>}
                      </button>
                    );
                  })}
                </div>
                <div className="example-key">
                  {[
                    [valid, "Pass"],
                    [bad, "Fail"],
                    [grey, "Unrated"],
                  ]
                    .filter(([color]) =>
                      bars.some((r) => byVerdict(r.item) === color),
                    )
                    .map(([color, label]) => (
                      <span key={color}>
                        <i className="dot" style={{ background: color }} />
                        {label}
                      </span>
                    ))}
                  <strong>{format(peak)} max</strong>
                </div>
              </div>
              <button className="primary" onClick={() => choose(story, data)}>
                {story.action}
                <ArrowRight size={16} />
              </button>
            </>
          )}
        </section>
      </div>
      <div className="example-foot between">
        <span>
          <Check size={15} />
          Saved runs · No model required
        </span>
        <button
          className="text-button"
          disabled={!data}
          onClick={() => data && choose({ ...story, view: "all" }, data)}
        >
          Browse all {files.length} maps <ArrowUpRight size={15} />
        </button>
      </div>
    </Dialog>
  );
}
