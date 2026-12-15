import {
  Component,
  useState,
  useMemo,
  useRef,
  useEffect,
  useCallback,
  type ReactNode,
} from "react";
import { createRoot } from "react-dom/client";
import { Execution } from "./Execution";
import {
  Box,
  Layers,
  FolderOpen,
  Download,
  SlidersHorizontal,
  Maximize2,
  Minimize2,
  RotateCcw,
  ArrowUpRight,
  Check,
  TableProperties,
  EyeOff,
  Move3d,
  Search,
  X,
  Columns2,
  SquareStack,
  ScanLine,
  Info,
  Copy,
  Pin,
  ChevronLeft,
  ChevronRight,
  FileBox,
  Focus,
  FileJson,
  ChartNoAxesColumn,
  CheckCircle2,
  AlertCircle,
  ScanSearch,
  LibraryBig,
} from "lucide-react";
import "@fontsource-variable/manrope/index.css";
import "@fontsource/ibm-plex-mono/latin-400.css";
import "@fontsource/ibm-plex-mono/latin-500.css";
import {
  type MapData,
  type Point,
  type Answer,
  type Parsed,
  hydrate,
  number,
  at,
  anchor,
  coord,
  names,
  dims,
  edge,
  ratio,
  indexAt,
  seek,
  raw,
  len,
  nearest,
  labelOf,
  compatible,
  firstDifference,
  completion,
  answerText,
} from "./data";
import {
  type Mode,
  type ComparisonField,
  sameGrader,
  sameVocabulary,
  modes,
  type Plot,
  geometry,
  displayBoxes,
  id,
  labelWeights,
  colorTable,
  segments,
  valid,
  bad,
  grey,
  focus,
} from "./plot";
import { Volume } from "./Volume";
import { Slice } from "./Slice";
import { Library, displayName } from "./Library";
import {
  type Boundary,
  BoundaryBar,
  distancePercent,
  inside,
  kinds,
  zoomBoundary,
} from "./Boundary";
import Reader from "./reader.worker?worker&inline";
import demoURL from "../../examples/ratio-71.lsmap?inline";
import "./style.css";

const pct = (x: number) =>
  x === 0
    ? "0%"
    : x < 0.0001
      ? "<0.01%"
      : (x * 100).toLocaleString("en", { maximumFractionDigits: 2 }) + "%";
const format = (x: bigint | number) => x.toLocaleString("en");
const asText = (v: string) => v.trim() || "(empty output)";
const fromBase64 = (encoded: string) =>
  Uint8Array.from(atob(encoded), (c) => c.charCodeAt(0)).buffer;
const download = (file: string, obj: unknown) => {
  const data = JSON.stringify(
    obj,
    (_, v) => (typeof v === "bigint" ? String(v) : v),
    2,
  );
  const url = URL.createObjectURL(
    new Blob([data], { type: "application/json" }),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download = file;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 500);
};
function read(buffer: ArrayBuffer, name: string) {
  return new Promise<MapData>((resolve, reject) => {
    const worker = new Reader();
    const stop = () => {
      clearTimeout(timer);
      worker.terminate();
    };
    const timer = setTimeout(() => {
      stop();
      reject(Error("The map is too large to validate in this browser."));
    }, 90000);
    worker.onerror = (e) => {
      stop();
      reject(Error(e.message || "Unable to start the map reader."));
    };
    worker.onmessage = ({
      data,
    }: {
      data: { result: Parsed; error?: string };
    }) => {
      stop();
      if (data.error) reject(Error(data.error));
      else hydrate(data.result, name).then(resolve, reject);
    };
    worker.postMessage(buffer, [buffer]);
  });
}
function Slider({
  map,
  q,
  i,
  ordinal,
  set,
  clip,
  toggle,
  disabled,
}: {
  map: MapData;
  q: Point;
  i: number;
  ordinal: boolean;
  set: (n: number) => void;
  clip: boolean;
  toggle: () => void;
  disabled: boolean;
}) {
  const axis = map.axes[i];
  const [text, setText] = useState(number(at(axis, q[i])));
  const [invalid, error] = useState(false);
  useEffect(() => {
    setText(number(at(axis, q[i])));
    error(false);
  }, [q, i, axis]);
  function apply() {
    const n = seek(axis, +text);
    if (!text.trim() || n < 0) {
      error(true);
      return;
    }
    error(false);
    set(n);
  }
  return (
    <div className="coordinate">
      <div className="between">
        <label htmlFor={"input" + i}>
          <span className={"axis-mark c" + i} />
          {names[i]}
        </label>
        <input
          id={"input" + i}
          aria-invalid={invalid}
          value={text}
          inputMode="decimal"
          title={
            "Binary32 · 0x" +
            raw(axis, q[i]).toString(16).padStart(8, "0") +
            " · ↑/↓ Step one value"
          }
          onChange={(e) => {
            setText(e.target.value);
            error(false);
          }}
          onBlur={apply}
          onKeyDown={(e) => {
            if (e.key === "ArrowUp" || e.key === "ArrowDown") {
              e.preventDefault();
              set(
                Math.max(
                  0,
                  Math.min(
                    len(axis) - 1,
                    q[i] + (e.key === "ArrowUp" ? 1 : -1),
                  ),
                ),
              );
            }
            if (e.key === "Enter") e.currentTarget.blur();
            if (e.key === "Escape") {
              error(false);
              setText(number(at(axis, q[i])));
            }
          }}
        />
      </div>
      {invalid && <div className="problem">Outside the recorded values</div>}
      <input
        type="range"
        aria-label={names[i] + " slider"}
        min={0}
        max={10000}
        step={1}
        value={Math.round(10000 * ratio(axis, q[i], ordinal))}
        style={
          {
            "--fill": `${ratio(axis, q[i], ordinal) * 100}%`,
          } as React.CSSProperties
        }
        disabled={len(axis) === 1}
        onChange={(e) => set(indexAt(axis, +e.target.value / 10000, ordinal))}
      />
      <div className="between ends">
        <span>{number(at(axis, 0))}</span>
        <button
          disabled={disabled}
          onClick={toggle}
          aria-pressed={clip}
          title={"Clip the 3D volume at this " + names[i] + " value"}
        >
          <ScanLine size={12} />
          {clip ? "Clipped" : "Clip"}
        </button>
        <span>{number(at(axis, len(axis) - 1))}</span>
      </div>
    </div>
  );
}
function TokenSequence({ answer, diff }: { answer: Answer; diff: number }) {
  const marker = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const el = marker.current;
    if (el?.parentElement)
      el.parentElement.scrollTop =
        el.offsetTop - el.parentElement.offsetTop - 45;
  }, [answer, diff]);
  if (diff < 0 || diff >= answer.ids.length) return <>{answer.ids.join(" ")}</>;
  return (
    <>
      {answer.ids.slice(0, diff).join(" ")}{" "}
      <span className="diff" ref={marker}>
        {answer.ids[diff]}
      </span>{" "}
      {answer.ids.slice(diff + 1).join(" ")}
    </>
  );
}
function Detail({
  map,
  q,
  answer,
  label,
  colors,
  other,
  pinned,
  pin,
  select,
}: {
  map: MapData;
  q: Point;
  answer: Answer | undefined;
  label: number;
  colors: string[];
  other?: MapData;
  pinned?: Point;
  pin: (v: Point | undefined) => void;
  select: (v: Point) => void;
}) {
  const [showTokens, tokens] = useState(false);
  const [big, setBig] = useState(false);
  const [copied, copy] = useState(false);
  const alt = other
    ? other.answers[labelOf(other, q) - 1]
    : pinned
      ? map.answers[labelOf(map, pinned) - 1]
      : undefined;
  const canCompareIds = !other || sameVocabulary(map, other);
  const diff =
    answer && alt && canCompareIds ? firstDifference(answer, alt) : -1;
  const text = showTokens
    ? answer?.ids.join(" ")
    : answer
      ? answerText(answer, map.metadata)
      : "";
  return (
    <div className="details">
      <div className="between">
        <div className="answer-id">
          <span style={{ background: colors[label] }} className="dot" />
          Answer {id(label)}
        </div>
        {answer?.verdict && (
          <span className={"badge " + answer.verdict}>{answer.verdict}</span>
        )}
      </div>
      <div className={"response " + (showTokens ? "mono" : "")}>
        {answer ? (
          showTokens ? (
            <TokenSequence answer={answer} diff={diff} />
          ) : (
            asText(answerText(answer, map.metadata))
          )
        ) : (
          "The selected region has not been computed."
        )}
      </div>
      {answer && map.metadata.thinking && (
        <div className="thought-status">
          Thinking · {completion(answer, map.metadata).state}
        </div>
      )}
      {answer && (
        <div className="between tiny">
          <span>
            {answer.ids.length} tokens <i />{" "}
            {answer.stop === "eog" ? "EOG" : "Limit"}
          </span>
          <div className="flex">
            {answer.ids.length > 32 && (
              <button title="Expand response" onClick={() => setBig(true)}>
                <Maximize2 size={14} />
              </button>
            )}
            {!other && (
              <button
                title={pinned ? "Unpin answer" : "Pin answer for comparison"}
                aria-pressed={!!pinned}
                onClick={() => pin(pinned ? undefined : q)}
              >
                <Pin size={14} />
              </button>
            )}
            <button
              onClick={() => tokens(!showTokens)}
              aria-pressed={showTokens}
            >
              {showTokens ? "Text" : "Token IDs"}
            </button>
            <button
              title="Copy output"
              onClick={() => {
                navigator.clipboard
                  .writeText(text ?? "")
                  .then(() => {
                    copy(true);
                    setTimeout(() => copy(false), 1300);
                  })
                  .catch(() => copy(false));
              }}
            >
              {copied ? <Check size={14} /> : <Copy size={14} />}
            </button>
          </div>
        </div>
      )}
      {(other || pinned) && (
        <div className="versus">
          {other ? (
            <strong>
              {other.name} · {other.metadata.mode}
              {alt?.verdict && <> · {alt.verdict}</>}
            </strong>
          ) : (
            pinned && (
              <button className="jump" onClick={() => select(pinned)}>
                Pinned {id(labelOf(map, pinned))} ·{" "}
                {coord(map, pinned).map(number).join(" / ")}
                <ArrowUpRight size={13} />
              </button>
            )
          )}
          <div className="response">
            {alt ? (
              showTokens ? (
                <TokenSequence answer={alt} diff={diff} />
              ) : (
                asText(answerText(alt, (other || map).metadata))
              )
            ) : (
              "Unknown"
            )}
          </div>
          {alt && answer && (
            <div className="tiny">
              {!canCompareIds
                ? "Token vocabularies not verified"
                : diff < 0
                  ? "Identical token sequence"
                  : "First difference at token " + diff + " (zero-based)"}
            </div>
          )}
        </div>
      )}
      {answer && big && (
        <div
          className="modal-back"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) setBig(false);
          }}
          onKeyDown={(e) => {
            if (e.key === "Escape") setBig(false);
          }}
        >
          <div
            role="dialog"
            aria-modal="true"
            aria-label="Expanded response"
            className="modal expanded-answer"
          >
            <div className="between">
              <h3>Answer {id(label)}</h3>
              <button
                className="icon"
                autoFocus
                aria-label="Close response"
                onClick={() => setBig(false)}
              >
                <X />
              </button>
            </div>
            <div className="between">
              <span>
                {answer.ids.length} tokens ·{" "}
                {answer.stop === "limit" ? "Token limit" : "EOG"}
              </span>
              <button onClick={() => tokens(!showTokens)}>
                {showTokens ? "Final text" : "Token IDs"}
              </button>
            </div>
            <pre>
              {showTokens ? (
                <TokenSequence answer={answer} diff={diff} />
              ) : (
                asText(answerText(answer, map.metadata))
              )}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
}

function App() {
  const [collection, setCollection] = useState<File[]>([]);
  const [library, openLibrary] = useState(false);
  const [active, setActive] = useState(0);
  const [compared, setCompared] = useState(-1);
  const ticket = useRef(0);
  const [map, setMap] = useState<MapData>();
  const [other, compare] = useState<MapData>();
  const [pinned, pin] = useState<Point>();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [q, setQ] = useState<Point>([0, 0, 0]);
  const [boundary, setBoundary] = useState<Boundary>();
  const [mode, setMode] = useState<Mode>("Answers");
  const [field, setField] = useState<ComparisonField>("Token IDs");
  const [view, setView] = useState<"3D" | "2D" | "1D">("3D");
  const [axis, setAxis] = useState(2);
  const [ordinal, setOrdinal] = useState(false);
  const [perspective, projection] = useState(false);
  const [opacity, setOpacity] = useState(1);
  const [clip, setClip] = useState([false, false, false]);
  const [isolated, isolate] = useState(false);
  const [reset, home] = useState(0);
  const [expanded, expand] = useState(false);
  const [info, showInfo] = useState(false);
  const [search, filter] = useState("");
  const [mobile, panel] = useState<"controls" | "answer" | null>(null);
  const [webgl, setWebgl] = useState(true);
  const [limit, more] = useState(50);
  const file = useRef<HTMLInputElement>(null);
  const second = useRef<HTMLInputElement>(null);
  const main = useRef<HTMLElement>(null);
  const selected = map ? labelOf(map, q) : 0;
  const weights = useMemo(() => (map ? labelWeights(map) : null), [map]);
  const colorFocus =
    mode === "Stability" || mode === "First divergence" ? selected : 0;
  const colors = useMemo(
    () =>
      map && weights ? colorTable(map, mode, colorFocus, weights.ordered) : [],
    [map, mode, colorFocus, weights],
  );
  const plot = useMemo<Plot | undefined>(
    () =>
      map
        ? {
            map,
            other,
            mode,
            colors,
            q,
            selected,
            ordinal,
            comparison: field,
            clip: view === "3D" ? clip : [false, false, false],
            isolated,
          }
        : undefined,
    [
      map,
      mode,
      q,
      other,
      colors,
      selected,
      ordinal,
      clip,
      view,
      isolated,
      field,
    ],
  );
  const cutKey =
    view === "3D" ? clip.map((flag, i) => (flag ? q[i] : -1)).join(",") : "";
  const pieces = useMemo(() => {
    try {
      return {
        items:
          plot && view !== "1D"
            ? displayBoxes(
                geometry(
                  plot,
                  view === "3D" && opacity === 1,
                  view === "2D" ? axis : -1,
                ),
                plot.map,
                ordinal,
              )
            : [],
        issue: "",
      };
    } catch (e) {
      return { items: [], issue: (e as Error).message };
    }
  }, [
    map,
    other,
    mode,
    colors,
    ordinal,
    view,
    cutKey,
    field,
    view === "2D" ? axis : -1,
    view === "2D" ? q[axis] : -1,
    opacity === 1,
    isolated,
    isolated ? selected : 0,
  ]);
  const boxes = pieces.items;
  const stable = useMemo(
    () =>
      map
        ? [
            nearest(map, q),
            nearest(map, q, true),
            ...(map.metadata.thinking ? [nearest(map, q, false, true)] : []),
          ]
        : [],
    [map, q],
  );
  const changes = useMemo(
    () =>
      map && view === "1D"
        ? segments(
            map,
            axis,
            q,
            mode === "Comparison" ? other : undefined,
            field,
          )
        : [],
    [map, view, axis, q, other, mode, field],
  );
  const visible = useMemo(
    () =>
      weights?.ordered.filter(
        (i) =>
          asText(answerText(map!.answers[i - 1], map!.metadata))
            .toLowerCase()
            .includes(search.toLowerCase()) || id(i).includes(search),
      ) || [],
    [map, weights, search],
  );
  const choose = useCallback((point: Point) => {
    setQ(point);
    setBoundary((b) => (b && inside(b, point) ? b : undefined));
    setError("");
  }, []);
  function inspectBoundary(
    data: MapData,
    ref: Point,
    kind: number,
    s: ReturnType<typeof nearest>,
  ) {
    if (!s?.best?.label || s.upper === null || !labelOf(data, ref)) return;
    const probe = zoomBoundary(data, ref, s.best.q, kind, s.exact, s.upper);
    setView("2D");
    setMode(kind === 1 ? "Correctness" : "Answers");
    setAxis(probe.fixed);
    setBoundary(probe);
    isolate(false);
    setOrdinal(false);
    panel(null);
  }
  const fallback = useCallback(() => {
    setWebgl(false);
    setView("2D");
  }, []);
  function update(i: number, n: number) {
    const next = [...q] as Point;
    next[i] = n;
    choose(next);
  }
  function resetView() {
    setBoundary(undefined);
    if (map) choose(anchor(map.axes, map.metadata.anchor));
    home((x) => x + 1);
    setClip([false, false, false]);
    isolate(false);
    setOpacity(1);
    setOrdinal(false);
    projection(false);
  }
  async function load(buf: ArrayBuffer, name: string, comparison = false) {
    const request = ++ticket.current;
    setError("");
    setLoading(true);
    try {
      const data = await read(buf, name);
      if (request !== ticket.current) return false;
      pin(undefined);
      setBoundary(undefined);
      if (comparison && map) {
        if (!compatible(map, data))
          throw Error("Comparison requires identical axes.");
        compare(data);
        setField(
          sameVocabulary(map, data)
            ? "Token IDs"
            : sameGrader(map, data)
              ? "Verdict"
              : "Final text",
        );
        setMode("Comparison");
      } else {
        setMap(data);
        const origin = anchor(data.axes, data.metadata.anchor);
        setQ(origin);
        setMode("Answers");
        compare(undefined);
        setCompared(-1);
        filter("");
        more(50);
        setClip([false, false, false]);
        isolate(false);
        home((x) => x + 1);
        if (data.counts[0] * 100n > 99n * data.total && labelOf(data, origin)) {
          const grade = nearest(data, origin, true);
          if (grade?.best?.label) inspectBoundary(data, origin, 1, grade);
          else inspectBoundary(data, origin, 0, nearest(data, origin));
        }
      }
      return true;
    } catch (e) {
      if (request === ticket.current) setError(String((e as Error).message));
      return false;
    } finally {
      if (request === ticket.current) setLoading(false);
    }
  }
  async function open(f?: File, comparison = false) {
    if (!f) return;
    if (f.size > 536870912) {
      setError("Browser limit is 512 MiB. Use lsm inspect for larger maps.");
      return;
    }
    try {
      return await load(await f.arrayBuffer(), f.name, comparison);
    } catch {
      setError("Could not read the file.");
    }
  }
  async function pickFiles(files: File[]) {
    if (files.length && (await open(files[0]))) {
      setCollection(files);
      setActive(0);
    }
  }
  async function switchMap(index: number, comparison = false) {
    if (comparison && index === -1) {
      compare(undefined);
      setCompared(-1);
      setMode("Answers");
      return;
    }
    if (
      index >= 0 &&
      index < collection.length &&
      (await open(collection[index], comparison))
    ) {
      if (comparison) setCompared(index);
      else setActive(index);
    }
  }
  useEffect(() => {
    const bundle = document
      .querySelector("#embedded-collection")
      ?.textContent?.trim();
    const embedded = document
      .querySelector("#embedded-map")
      ?.textContent?.trim();
    if (bundle) {
      try {
        const files = JSON.parse(bundle).map(
          ([name, s]: [string, string]) => new File([fromBase64(s)], name),
        );
        pickFiles(files);
      } catch {
        setError("Invalid collection.");
        setLoading(false);
      }
    } else if (embedded) load(fromBase64(embedded), "Embedded map");
    else if (demoURL.startsWith("data:"))
      load(fromBase64(demoURL.split(",")[1]), "ratio-71.lsmap");
    else
      fetch(demoURL)
        .then((s) => s.arrayBuffer())
        .then((buf) => load(buf, "ratio-71.lsmap"));
    const escape = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        panel(null);
        showInfo(false);
        expand(false);
      }
    };
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, []);
  const answer = map?.answers[selected - 1];
  const meta = map?.metadata;
  const example = meta?.example;
  const label = displayName(
    example?.alias ||
      meta?.profile?.source?.id ||
      meta?.profile?.backend ||
      "Response map",
  );
  const save = () => {
    if (!map) return;
    download("selection.json", {
      file: map.name,
      point: coord(map, q),
      label: selected,
      answer,
      metadata: map.metadata,
      domain: map.axes,
      ordinalBounds: Array.from(
        map.rows.slice(map.lookup(q) * 7, map.lookup(q) * 7 + 6),
      ),
      token: stable[0],
      verdict: stable[1],
      comparison: other && {
        name: other.name,
        mode: other.metadata.mode,
        field,
        answer: other.answers[labelOf(other, q) - 1] ?? null,
      },
      finalText: stable[2],
      boundary: boundary && {
        kind: kinds[boundary.kind],
        reference: coord(map, boundary.ref),
        change: coord(map, boundary.alt),
        distance: boundary.upper,
        exact: boundary.exact,
        firstDifference: boundary.first,
      },
    });
  };
  const sliceAxes = names.filter((_, k) => k !== axis);
  return (
    <div
      className={"app" + (expanded ? " wide" : "")}
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        pickFiles(Array.from(e.dataTransfer.files));
      }}
    >
      <a className="skip" href="#plot">
        Skip to map
      </a>
      <input
        hidden
        type="file"
        ref={file}
        multiple
        aria-label="Select map file"
        accept=".lsmap"
        onChange={(e) => {
          pickFiles(Array.from(e.target.files ?? []));
          e.target.value = "";
        }}
      />
      <input
        hidden
        type="file"
        ref={second}
        aria-label="Select comparison file"
        accept=".lsmap"
        onChange={(e) => {
          open(e.target.files?.[0], true);
          e.target.value = "";
        }}
      />
      <header>
        <div className="brand">
          <div className="logo">
            <Layers size={23} strokeWidth={2.2} />
          </div>
          <h1>LLM Sampling Maps</h1>
        </div>
        {map && (
          <button
            className="filename"
            onClick={() => showInfo(true)}
            title="Inspect map metadata"
          >
            <FileBox size={15} />
            <span>{map.name}</span>
            <Info size={14} />
          </button>
        )}
        <div className="actions">
          {map && (
            <>
              <button
                className={"action compare" + (other ? " on" : "")}
                onClick={() => {
                  if (other) {
                    compare(undefined);
                    setCompared(-1);
                    setMode("Answers");
                  } else second.current?.click();
                }}
                title={other ? "Remove comparison" : "Compare maps"}
              >
                {other ? <X /> : <Columns2 />}
                <span>{other ? "Remove" : "Compare"}</span>
              </button>
              <button
                className="action"
                onClick={save}
                title="Export selection as JSON"
              >
                <Download />
                <span>Export</span>
              </button>
            </>
          )}
          <button className="primary" onClick={() => file.current?.click()}>
            <FolderOpen size={16} />
            Open map
          </button>
        </div>
      </header>
      {collection.length > 1 && (
        <div className="collection">
          <button
            className="library-trigger"
            title="Browse maps"
            aria-label="Browse maps"
            disabled={loading}
            onClick={() => openLibrary(true)}
          >
            <LibraryBig size={15} />
            <span>Library</span>
          </button>
          <button
            className="icon"
            title="Previous map"
            disabled={loading || active === 0}
            onClick={() => switchMap(active - 1)}
          >
            <ChevronLeft />
          </button>
          <span className="position">
            {active + 1} / {collection.length}
          </span>
          <button
            className="icon"
            title="Next map"
            disabled={loading || active === collection.length - 1}
            onClick={() => switchMap(active + 1)}
          >
            <ChevronRight />
          </button>
          <select
            aria-label="Active map"
            disabled={loading}
            value={active}
            onChange={(e) => switchMap(+e.target.value)}
          >
            {collection.map((f, i) => (
              <option key={i} value={i}>
                {f.name}
              </option>
            ))}
          </select>
          <select
            aria-label="Compare with another map"
            disabled={loading}
            value={compared}
            onChange={(e) => switchMap(+e.target.value, true)}
          >
            <option value={-1}>Compare with…</option>
            {collection.map((f, i) => (
              <option key={i} disabled={i === active} value={i}>
                {f.name}
              </option>
            ))}
          </select>
        </div>
      )}
      {library && (
        <Library
          files={collection}
          active={active}
          close={() => openLibrary(false)}
          select={(index, comparison) => {
            openLibrary(false);
            switchMap(index, comparison);
          }}
        />
      )}
      {loading && (
        <div className="loading" role="status">
          Reading map…
        </div>
      )}
      {error && (
        <div className="error" role="alert">
          <AlertCircle size={16} />
          {error}
          <button onClick={() => setError("")} aria-label="Dismiss error">
            <X size={15} />
          </button>
        </div>
      )}
      {map && meta && plot && weights && (
        <>
          <div className="mobilebar">
            <button onClick={() => panel("controls")}>
              <SlidersHorizontal size={16} />
              Parameters
            </button>
            <button onClick={() => showInfo(true)}>{label}</button>
            <button onClick={() => panel("answer")}>
              <span className="dot" style={{ background: colors[selected] }} />
              Answer {id(selected)}
            </button>
          </div>
          {mobile && (
            <button
              className="shade"
              aria-label="Close panel"
              onClick={() => panel(null)}
            />
          )}
          <div className="workspace">
            <aside className={"left " + (mobile === "controls" ? "open" : "")}>
              <div className="section model">
                <div className="between">
                  <h2>Run details</h2>
                  <button
                    className="icon"
                    aria-label="Run metadata"
                    onClick={() => showInfo(true)}
                  >
                    <Info size={15} />
                  </button>
                </div>
                <div className="model-name">{label}</div>
                <div className="tags">
                  <span>{meta.mode}</span>
                  {meta.profile?.kv && (
                    <span>KV {meta.profile.kv.toUpperCase()}</span>
                  )}
                  <span>k {meta.top_k}</span>
                  {typeof meta.thinking === "boolean" && (
                    <span>Thinking {meta.thinking ? "on" : "off"}</span>
                  )}
                </div>
                <div className="run-grid">
                  <div>
                    <small>Seed</small>
                    <strong>{meta.seed}</strong>
                  </div>
                  <div>
                    <small>Limit</small>
                    <strong>{meta.max_tokens}</strong>
                  </div>
                  <div>
                    <small>Answers</small>
                    <strong>{format(map.answers.length)}</strong>
                  </div>
                  <div>
                    <small>Regions</small>
                    <strong>{format(map.n)}</strong>
                  </div>
                </div>
              </div>
              <div className="section">
                <div className="between">
                  <h2>Parameters</h2>
                  <button
                    className="icon"
                    title="Reset parameters and camera"
                    onClick={resetView}
                  >
                    <RotateCcw size={15} />
                  </button>
                </div>
                {dims.map((i) => (
                  <Slider
                    key={i}
                    map={map}
                    q={q}
                    i={i}
                    ordinal={ordinal}
                    set={(n) => update(i, n)}
                    clip={clip[i]}
                    disabled={view !== "3D"}
                    toggle={() =>
                      setClip(clip.map((x, j) => (i === j ? !x : x)))
                    }
                  />
                ))}
              </div>
              <div className="section options">
                <h2>Display</h2>
                {mode === "Comparison" && other && (
                  <label className="between">
                    Compare by
                    <select
                      aria-label="Compare by"
                      value={field}
                      onChange={(e) =>
                        setField(e.target.value as ComparisonField)
                      }
                    >
                      <option disabled={!sameVocabulary(map, other)}>
                        Token IDs
                      </option>
                      <option>Final text</option>
                      <option disabled={!sameGrader(map, other)}>
                        Verdict
                      </option>
                    </select>
                  </label>
                )}
                <label className="between">
                  Axis scale
                  <select
                    value={ordinal ? "ordinal" : "numeric"}
                    onChange={(e) => setOrdinal(e.target.value === "ordinal")}
                  >
                    <option value="numeric">Numeric</option>
                    <option value="ordinal">Bit index</option>
                  </select>
                </label>
                {view === "3D" && (
                  <>
                    <label className="between">
                      Projection
                      <select
                        value={perspective ? "perspective" : "parallel"}
                        onChange={(e) =>
                          projection(e.target.value === "perspective")
                        }
                      >
                        <option value="parallel">Orthographic</option>
                        <option value="perspective">Perspective</option>
                      </select>
                    </label>
                    <label className="between">
                      Opacity
                      <input
                        type="range"
                        min={10}
                        max={100}
                        value={Math.round(opacity * 100)}
                        onChange={(e) => setOpacity(+e.target.value / 100)}
                      />
                      <small>{Math.round(opacity * 100)}%</small>
                    </label>
                  </>
                )}
              </div>
            </aside>
            <main id="plot" tabIndex={-1} ref={main}>
              <div className="toolbar">
                <div className="segmented" aria-label="Dimensions">
                  {(["3D", "2D", "1D"] as const).map((v, i) => (
                    <button
                      key={v}
                      disabled={!webgl && i === 0}
                      aria-pressed={v === view}
                      onClick={() => {
                        setView(v);
                        setBoundary(undefined);
                        isolate(false);
                      }}
                    >
                      {[<Box />, <SquareStack />, <ScanLine />][i]}
                      {v}
                    </button>
                  ))}
                </div>
                <div className="colorby">
                  <ChartNoAxesColumn size={15} />
                  <select
                    aria-label="Color by"
                    value={mode}
                    onChange={(e) => setMode(e.target.value as Mode)}
                  >
                    {modes.map((m) => (
                      <option
                        disabled={
                          (m === "Comparison" && !other) ||
                          (m === "Thinking" && !map.metadata.thinking)
                        }
                        key={m}
                      >
                        {m}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="flex righttools">
                  <button
                    className="icon"
                    title="Reset camera"
                    onClick={() => home((x) => x + 1)}
                    disabled={view !== "3D"}
                  >
                    <RotateCcw />
                  </button>
                  <button
                    className="icon"
                    title={expanded ? "Exit focus mode" : "Focus map"}
                    onClick={() => expand(!expanded)}
                  >
                    {expanded ? <Minimize2 /> : <Maximize2 />}
                  </button>
                </div>
              </div>
              <div className="plot-area">
                {view !== "3D" && (
                  <div className="slice-bar">
                    <span>{view === "2D" ? "Fixed axis" : "Vary"}</span>
                    <select
                      aria-label="Slice axis"
                      value={axis}
                      onChange={(e) => {
                        setBoundary(undefined);
                        setAxis(+e.target.value);
                      }}
                    >
                      {names.map((n, i) => (
                        <option key={i} value={i}>
                          {n}
                        </option>
                      ))}
                    </select>
                    {view === "2D" && (
                      <span className="mono">
                        = {number(at(map.axes[axis], q[axis]))}
                      </span>
                    )}
                  </div>
                )}
                {view === "3D" && boxes.length > 0 && (
                  <Volume
                    plot={plot}
                    boxes={boxes}
                    perspective={perspective}
                    opacity={opacity}
                    reset={reset}
                    onSelect={choose}
                    onFallback={fallback}
                  />
                )}
                {view === "2D" && boundary && (
                  <BoundaryBar
                    entry={boundary}
                    map={map}
                    q={q}
                    choose={choose}
                    close={() => setBoundary(undefined)}
                  />
                )}
                {view === "2D" && (
                  <Slice
                    plot={plot}
                    boxes={boxes}
                    fixed={axis}
                    boundary={boundary}
                    onSelect={choose}
                  />
                )}
                {view === "1D" && (
                  <div className="intervals">
                    <h3>{names[axis]} intervals</h3>
                    <p>
                      At the selected {sliceAxes[0].toLowerCase()} and{" "}
                      {sliceAxes[1].toLowerCase()}
                    </p>
                    <div className="strip">
                      {changes.map((c, i) => (
                        <button
                          key={i}
                          title={id(c.label)}
                          style={{
                            width:
                              (edge(map.axes[axis], c.end, ordinal) -
                                edge(map.axes[axis], c.start, ordinal)) *
                                100 +
                              "%",
                            background: c.compareColor ?? colors[c.label],
                          }}
                          onClick={() => update(axis, c.start)}
                        />
                      ))}
                    </div>
                    <div className="interval-row table-header">
                      <span>First</span>
                      <span>Last</span>
                      <span>Answer</span>
                    </div>
                    <div className="interval-scroll">
                      {changes.map((c, i) => (
                        <button
                          key={i}
                          className={
                            "interval-row " +
                            (c.start <= q[axis] && q[axis] < c.end
                              ? "active"
                              : "")
                          }
                          onClick={() => update(axis, c.start)}
                        >
                          <span>{number(at(map.axes[axis], c.start))}</span>
                          <span>{number(at(map.axes[axis], c.end - 1))}</span>
                          <span>
                            <i
                              className="dot"
                              style={{
                                background: c.compareColor ?? colors[c.label],
                              }}
                            />
                            {id(c.label)}
                          </span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
                {view !== "1D" && !boxes.length && (
                  <div className="empty">
                    {pieces.issue ||
                      "No visible regions. Reset the clipping planes or selection."}
                  </div>
                )}
                {view === "3D" && (
                  <div className="mode-tools">
                    <button
                      onClick={() => isolate(!isolated)}
                      aria-pressed={isolated}
                      title="Show only the selected answer"
                    >
                      {isolated ? <EyeOff size={15} /> : <Focus size={15} />}
                      {isolated ? "Show all" : "Isolate"}
                    </button>
                  </div>
                )}
                {view === "3D" && (
                  <div className="help">
                    <Move3d size={14} /> Drag to rotate <i /> Scroll to zoom{" "}
                    <i /> Click to select
                  </div>
                )}
              </div>
              <Legend plot={plot} ordered={weights.ordered} />
              <div className="readout">
                <span className="fine">
                  {!webgl
                    ? "WebGL unavailable · 2D enabled"
                    : ordinal
                      ? "Ordinal axes"
                      : "Numeric axes"}
                </span>
                {dims.map((i) => (
                  <span key={i}>
                    {["T", "Top-p", "Min-p"][i]}{" "}
                    <strong>{number(at(map.axes[i], q[i]))}</strong>
                  </span>
                ))}
              </div>
            </main>
            <aside className={"right " + (mobile === "answer" ? "open" : "")}>
              <div className="section inspector">
                <div className="between">
                  <h2>Inspector</h2>
                  <button
                    className="icon"
                    title="Export selection"
                    onClick={save}
                  >
                    <FileJson size={16} />
                  </button>
                </div>
                {example?.question && (
                  <div className="question">{example.question}</div>
                )}
                <Detail
                  map={map}
                  pinned={pinned}
                  pin={pin}
                  select={choose}
                  q={q}
                  answer={answer}
                  label={selected}
                  colors={colors}
                  other={other}
                />
                <div className="between subhead">
                  Nearest change{" "}
                  <span title="Distances use the original map axes, including when a slice is magnified. Inspect a change to compare neighboring settings.">
                    <Info size={13} />
                  </span>
                </div>
                {stable.map((s, i) => (
                  <div className="distance-row" key={i}>
                    <button
                      className="distance"
                      disabled={!s?.best}
                      title={
                        s?.best
                          ? "Go to the nearest observed change"
                          : "No witness available"
                      }
                      onClick={() => {
                        if (s?.best) choose(s.best.q);
                      }}
                    >
                      <span>{kinds[i]}</span>
                      <strong>
                        {!s
                          ? "Unrated"
                          : s.upper === null
                            ? s.exact
                              ? "Unchanged"
                              : "Unknown"
                            : (s.exact ? "" : "≤ ") +
                              (s.upper < 0.01
                                ? distancePercent(s.upper)
                                : pct(s.upper))}
                      </strong>
                      <ArrowUpRight size={14} />
                    </button>
                    {s?.best?.label ? (
                      <button
                        className="probe-trigger"
                        title={
                          "Inspect " + kinds[i].toLowerCase() + " boundary"
                        }
                        onClick={() => inspectBoundary(map, q, i, s)}
                      >
                        <ScanSearch size={15} />
                      </button>
                    ) : null}
                  </div>
                ))}
                <details className="more">
                  <summary>Change coordinates</summary>
                  {stable.map((s, i) =>
                    s?.best && answer ? (
                      <div className="witness" key={i}>
                        <strong>
                          {["Token", "Verdict", "Final text"][i]} ·{" "}
                          {s.best.label ? id(s.best.label) : "Prefix witness"}
                        </strong>
                        <span>
                          {coord(map, s.best.q).map(number).join(" / ")}
                        </span>
                        <span>
                          First difference at index{" "}
                          {s.best.first ??
                            firstDifference(
                              answer,
                              map.answers[s.best.label - 1],
                            )}
                        </span>
                        {!s.exact && s.lower !== null && (
                          <span>Distance ≥ {pct(s.lower)}</span>
                        )}
                      </div>
                    ) : null,
                  )}
                  {!stable.some((s) => s?.best) && (
                    <p>No known change in this map.</p>
                  )}
                </details>
                <details className="more">
                  <summary>Exact region bounds</summary>
                  {dims.map((i) => {
                    const j = map.lookup(q) * 7 + i * 2;
                    return (
                      <div key={i}>
                        {names[i]}{" "}
                        <span>
                          {number(at(map.axes[i], map.rows[j]))} –{" "}
                          {number(at(map.axes[i], map.rows[j + 1] - 1))}
                        </span>
                      </div>
                    );
                  })}
                </details>
              </div>
              <div className="section list">
                <div className="between">
                  <h2>
                    All answers <strong>{map.answers.length}</strong>
                  </h2>
                  <TableProperties size={15} />
                </div>
                <label className="search">
                  <Search size={15} />
                  <input
                    aria-label="Search answers"
                    placeholder="Search answers"
                    value={search}
                    onChange={(e) => {
                      filter(e.target.value);
                      more(50);
                    }}
                  />
                </label>
                <div className="between table-header">
                  <span>Output</span>
                  <span title="Numerical volume fraction, uniform weighting for grid axes">
                    Share
                  </span>
                </div>
                <div className="answers">
                  {visible.slice(0, limit).map((i) => {
                    const a = map.answers[i - 1],
                      r = weights.centers[i] * 7;
                    return (
                      <button
                        key={i}
                        aria-pressed={i === selected}
                        title={
                          id(i) + " · " + answerText(a, meta).slice(0, 200)
                        }
                        onClick={() => {
                          choose(
                            dims.map(
                              (j) =>
                                map.rows[r + 2 * j] +
                                Math.floor(
                                  (map.rows[r + 2 * j + 1] -
                                    map.rows[r + 2 * j] -
                                    1) /
                                    2,
                                ),
                            ) as Point,
                          );
                          panel(null);
                        }}
                      >
                        <span
                          style={{ background: colors[i] }}
                          className="dot"
                        />
                        <span className="snippet">
                          {asText(answerText(a, meta))}
                        </span>
                        {a.verdict === "pass" && (
                          <CheckCircle2 size={13} color={valid} />
                        )}
                        <span
                          className="weight"
                          title={
                            format(map.counts[i]) +
                            " settings · " +
                            distancePercent(weights.shares[i]) +
                            " by numeric volume, with uniform grid weights"
                          }
                        >
                          {weights.shares[i] > 0 && weights.shares[i] < 0.0001
                            ? (weights.shares[i] * 100).toExponential(1) + "%"
                            : pct(weights.shares[i])}
                        </span>
                      </button>
                    );
                  })}
                  {visible.length > limit && (
                    <button
                      className="more-btn"
                      onClick={() => more(limit + 50)}
                    >
                      Show more
                    </button>
                  )}
                  {!visible.length && (
                    <span className="muted">No matching answers</span>
                  )}
                </div>
              </div>
            </aside>
          </div>
          <footer>
            <span className={map.counts[0] ? "incomplete" : "ok"}>
              <i />
              {map.counts[0] ? "Partial map" : "Complete map"}
            </span>
            <span
              title="Number of distinct parameter triples"
              className="cardinality"
            >
              {format(map.total)} settings
            </span>
            {map.counts[0] > 0n && (
              <span className="remaining">{format(map.counts[0])} unknown</span>
            )}
            <span className="local">Offline viewer</span>
          </footer>
          {info && (
            <div
              className="modal-back"
              onMouseDown={(e) => {
                if (e.target === e.currentTarget) showInfo(false);
              }}
            >
              <div
                role="dialog"
                aria-modal="true"
                aria-label="Map metadata"
                className="modal profile-modal"
              >
                <div className="between">
                  <h3>Map metadata</h3>
                  <button
                    className="icon"
                    aria-label="Close metadata"
                    autoFocus
                    onClick={() => showInfo(false)}
                  >
                    <X />
                  </button>
                </div>
                <Execution meta={meta} partial={map.counts[0] > 0n} answers={map.answers} />
                <p>
                  Each region includes both listed end values. The share uses
                  numerical width for binary32 ranges and equal weights for grid
                  coordinates.
                </p>
                <details open={!meta.stats?.depths}>
                  <summary>Raw metadata</summary>
                  <pre>{JSON.stringify(meta, null, 2)}</pre>
                </details>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
function Legend({ plot, ordered }: { plot: Plot; ordered: number[] }) {
  const { mode, colors } = plot;
  const items: Record<string, [string, string][]> = {
    Correctness: [
      ["Pass", valid],
      ["Fail", bad],
      ["Unrated", grey],
    ],
    Termination: [
      ["EOG", valid],
      ["Token limit", "#ec993b"],
    ],
    Thinking: [
      ["Active", valid],
      ["Empty", "#ec993b"],
      ["Unfinished", bad],
      ["Absent", grey],
    ],
    Coverage: [
      ["Computed", focus],
      ["Unknown", grey],
    ],
    Stability: [
      ["Same sequence", focus],
      ["Different", "#e1e6ee"],
    ],
    Comparison: [
      [
        plot.comparison === "Token IDs"
          ? "Same tokens"
          : plot.comparison === "Verdict"
            ? "Same verdict"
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
  const rows =
    items[mode] || ordered.slice(0, 5).map((i) => [id(i), colors[i]]);
  return (
    <div className="legend">
      {rows.map(([t, c]) => (
        <span key={t}>
          <i className="dot" style={{ background: c }} />
          {t}
        </span>
      ))}
      {mode === "Answers" && ordered.length > 5 && (
        <span>+{ordered.length - 5} more</span>
      )}
    </div>
  );
}
class Catch extends Component<{ children: ReactNode }, { error: boolean }> {
  state = { error: false };
  static getDerivedStateFromError() {
    return { error: true };
  }
  render() {
    return this.state.error ? (
      <div role="alert" className="fatal">
        The map could not be displayed.{" "}
        <button onClick={() => location.reload()}>Reload viewer</button>
      </div>
    ) : (
      this.props.children
    );
  }
}
createRoot(document.getElementById("root")!).render(
  <Catch>
    <App />
  </Catch>,
);
