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
import { timingPairs } from "./Execution";
import {
  type MapData,
  type Answer,
  type Point,
  anchor,
  coord,
  firstDifference,
  labelOf,
  len,
  number,
} from "./data";
import { valid, bad, grey, focus, id } from "./plot";
import { gradeOf } from "./format";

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
    title: "Beyond a 27-point grid",
    task: "HumanEval 76",
    detail:
      "The code passed at all 27 sampled settings. Between them, two generated programs contain a Python syntax error. Try changing temperature and min-p separately, then together.",
    action: "Compare the programs",
    view: "boundary",
  },
  {
    files: ["joint-change"],
    title: "A result before full coverage",
    task: "HumanEval 129",
    detail:
      "Changing temperature and top-p together switches the program’s test verdict. Every uncomputed region is farther from A, so the distance to B is exact.",
    action: "Compare the four points",
    view: "boundary",
  },
  {
    files: ["rotation"],
    title: "A change after 4,344 tokens",
    task: "HumanEval 154",
    detail:
      "The two generations share 4,344 tokens before producing programs with different test verdicts. Expand the responses and jump to the first token difference.",
    action: "Inspect the boundary",
    view: "boundary",
  },
  {
    files: ["schedule", "schedule-plain"],
    title: "Thinking on and off",
    task: "Job scheduling",
    detail:
      "The model’s code passes at 17 of 27 settings with thinking on and at none with it off. Two settings have no grade. Pick a column to compare both outputs at the same coordinates.",
    action: "Compare verdicts",
    view: "thinking",
  },
  {
    files: ["primes-71", "primes-137"],
    title: "Same settings, different seed",
    task: "HumanEval 96",
    detail:
      "Each seed gives one program across the whole local range. In a check of inputs 0 to 256, the program from seed 71 first failed at 9. The one from seed 137 passed every case.",
    action: "Compare seeds",
    view: "compare",
  },
  {
    files: ["ledger"],
    title: "Trace long responses",
    task: "Versioned ledger",
    detail:
      "Both responses continued past the earlier cutoff. Truncating the longer run at 16,384 tokens reproduced the previous map. Select a path to inspect it or compare both outputs.",
    action: "Compare both responses",
    view: "length",
  },
  {
    files: ["decode-fast"],
    title: "Compare map build times",
    task: "HumanEval 38",
    detail:
      "On one RTX 4090, single-sequence and batched decoding produced the same map. Candidate IDs and scores matched bit for bit at every prefix.",
    action: "Inspect the measured run",
    view: "timing",
  },
  {
    files: ["ratio-71", "ratio-42"],
    title: "From 540 to 126",
    task: "Water tank",
    detail:
      "A tank is 30% full with 54 liters. It needs another 126 liters. The model answers 540 at the reference. Select the verdict distance to find the nearest setting that gives 126.",
    action: "Open the map",
    view: "answers",
  },
];

// Only bundled examples may be opened by a link. Never use a URL as a file source.
export function linkedStory(name: string | null) {
  return stories.find((story) => story.files[0] === name);
}

export function readStory(
  story: Story,
  files: File[],
  load: (file: File) => Promise<MapData>,
) {
  return Promise.all(
    story.files.map((name) => {
      const file = files.find((f) => f.name === name + ".lsmap");
      if (!file) return Promise.reject(new Error("Missing example file."));
      return load(file);
    }),
  );
}

const format = (n: number) => n.toLocaleString("en");
function byVerdict(a: Answer) {
  return a.verdict === "pass" ? valid : a.verdict === "fail" ? bad : grey;
}

function VerdictKey({ answers }: { answers: Answer[] }) {
  return (
    <div className="example-key">
      Model answer
      {[
        [valid, "Pass"],
        [bad, "Fail"],
        [grey, "Unrated"],
      ]
        .filter(([color]) => answers.some((a) => byVerdict(a) === color))
        .map(([color, label]) => (
          <span key={color}>
            <i className="dot" style={{ background: color }} />
            {label}
          </span>
        ))}
    </div>
  );
}

function TimingChart({ map }: { map: MapData }) {
  const timing = timingPairs(map.metadata);
  if (!timing) return null;
  const peak = Math.max(...timing.pairs.flatMap(([, a, b]) => [a, b]));
  return (
    <section className="example-chart" aria-label="Map build times">
      {timing.pairs.map(([name, base, trial]) => (
        <div className="example-pair" key={name}>
          <div className="between">
            <strong>{name}</strong>
            <b>{(base / trial).toFixed(2)}×</b>
          </div>
          {[base, trial].map((t, i) => (
            <div className="example-timing" key={i}>
              <span>{i ? "Batched" : "Single sequence"}</span>
              <i
                style={{
                  width: (t / peak) * 100 + "%",
                  background: i ? focus : "#88a3c6",
                }}
              />
              <strong>{t.toFixed(2)} s</strong>
            </div>
          ))}
        </div>
      ))}
      <div className="example-key">
        {format(timing.prefixes)} matched prefixes · 1 RTX 4090
      </div>
    </section>
  );
}

function ResponsePaths({
  map,
  open,
}: {
  map: MapData;
  open: (label: number) => void;
}) {
  const reference = labelOf(map, anchor(map.axes, map.metadata.anchor));
  const shared = firstDifference(map.answers[0], map.answers[1]);
  const peak = Math.max(...map.answers.map((a) => a.ids.length));
  const earlierCap = 16384;
  return (
    <section className="example-chart" aria-label="Shared and distinct tokens">
      <div className="between">
        <strong>Generated tokens</strong>
        <span>Run limit {format(map.metadata.max_tokens)}</span>
      </div>
      <div className="example-paths">
        {map.answers.map((a, i) => (
          <button key={i} onClick={() => open(i + 1)}>
            <span className="between">
              <b>{i + 1 === reference ? "Reference" : "Alternative"}</b>
              <span>
                {format(a.ids.length)} ·{" "}
                {a.stop === "eog" ? "End token" : "Token limit"}
              </span>
            </span>
            <span className="path-track">
              <i style={{ width: (shared / peak) * 100 + "%" }} />
              <i
                style={{ width: ((a.ids.length - shared) / peak) * 100 + "%" }}
              />
              <i
                className="cutoff"
                style={{ left: (earlierCap / peak) * 100 + "%" }}
              />
            </span>
          </button>
        ))}
      </div>
      <div className="example-key">
        <span>
          <i className="dot shared-path" />
          {format(shared)} shared tokens
        </span>
        <span>
          <i className="dot new-path" />
          Continuation
        </span>
        <span>
          <i className="cutoff" /> Earlier cutoff {format(earlierCap)}
        </span>
      </div>
    </section>
  );
}

function ThinkingGrid({
  maps,
  open,
}: {
  maps: MapData[];
  open: (q: Point) => void;
}) {
  const [target, setTarget] = useState<Point>(() =>
    anchor(maps[0].axes, maps[0].metadata.anchor),
  );
  const [a, b, c] = maps[0].axes.map(len);
  const describe = (q: Point) => {
    const [t, p, m] = coord(maps[0], q).map(number);
    return "T " + t + " · Top-p " + p + " · Min-p " + m;
  };
  const outputs = (q: Point) => maps.map((m) => m.answers[labelOf(m, q) - 1]);
  const verdicts = (answers: Answer[]) =>
    "On " + gradeOf(answers[0]) + " · Off " + gradeOf(answers[1]);
  return (
    <section className="example-chart" aria-label="Answer grades by setting">
      <div className="between">
        <strong>Thinking</strong>
        <span>
          {a * b * c} settings · Seed {maps[0].metadata.seed}
        </span>
      </div>
      <div className="example-settings">
        <div>
          <span>On</span>
          <span>Off</span>
        </div>
        {Array.from({ length: a * b * c }, (_, i) => {
          const q: Point = [
            Math.floor(i / (b * c)),
            Math.floor(i / c) % b,
            i % c,
          ];
          const answers = outputs(q);
          const title = describe(q) + " · " + verdicts(answers);
          return (
            <button
              key={i}
              aria-label={title}
              data-active={target.every((x, j) => x === q[j])}
              onMouseEnter={() => setTarget(q)}
              onFocus={() => setTarget(q)}
              onClick={() => open(q)}
            >
              {answers.map((answer, j) => (
                <i key={j} style={{ background: byVerdict(answer) }} />
              ))}
            </button>
          );
        })}
      </div>
      <div className="between example-point">
        <span>{describe(target)}</span>
        <span>{verdicts(outputs(target))}</span>
      </div>
      <VerdictKey answers={maps.flatMap((m) => m.answers)} />
    </section>
  );
}

export function Examples({
  files,
  load,
  choose,
  close,
}: {
  files: File[];
  load: (f: File) => Promise<MapData>;
  choose: (story: Story, data: MapData[], target?: number | Point) => void;
  close: () => void;
}) {
  const [index, select] = useState(0);
  const [result, store] = useState<{ index: number; maps: MapData[] }>();
  const [error, setError] = useState("");
  const story = stories[index];
  useEffect(() => {
    let active = true;
    setError("");
    readStory(story, files, load)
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
  const paired = story.view === "compare";
  const bars = map
    ? paired && data
      ? data.map((m) => {
          const label = labelOf(m, anchor(m.axes, m.metadata.anchor));
          return {
            label,
            item: m.answers[label - 1],
            name: "Seed " + m.metadata.seed,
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
                {map.counts[0] ? "Partial coverage" : "Full coverage"}
              </div>
              <h4>{story.title}</h4>
              <p>{story.detail}</p>
              {story.view === "timing" ? (
                <TimingChart map={map} />
              ) : story.view === "length" ? (
                <ResponsePaths
                  map={map}
                  open={(label) => choose(story, data, label)}
                />
              ) : story.view === "thinking" ? (
                <ThinkingGrid
                  maps={data}
                  open={(point) => choose(story, data, point)}
                />
              ) : (
                <div className="example-chart">
                  <div className="between">
                    <strong>
                      {paired
                        ? "Tokens at the reference"
                        : "Tokens per response"}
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
                        " tokens · Model answer " +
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
                  <VerdictKey answers={bars.map((r) => r.item)} />
                </div>
              )}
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
