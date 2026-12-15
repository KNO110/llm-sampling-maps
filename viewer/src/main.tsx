import {
  Component,
  useState,
  useMemo,
  useRef,
  useEffect,
  useLayoutEffect,
  useCallback,
  type ReactNode,
} from "react";
import { createRoot } from "react-dom/client";
import { Detail } from "./Detail";
import { Slider } from "./Slider";
import { Legend } from "./Legend";
import { pct, format, gradeOf, asText } from "./format";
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
  EyeOff,
  Move3d,
  Search,
  X,
  Columns2,
  SquareStack,
  ScanLine,
  Info,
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
  CircleHelp,
  ChevronDown,
  Undo2,
  Redo2,
  ListFilter,
  ArrowUpDown,
  XCircle,
  Clipboard,
  CheckCheck,
  BookOpen,
  ArrowLeft,
  ArrowLeftRight,
} from "lucide-react";
import "@fontsource-variable/manrope/index.css";
import "@fontsource/ibm-plex-mono/latin-400.css";
import "@fontsource/ibm-plex-mono/latin-500.css";
import {
  type MapData,
  type Point,
  type Parsed,
  hydrate,
  number,
  at,
  anchor,
  coord,
  names,
  dims,
  edge,
  nearest,
  labelOf,
  compatible,
  firstDifference,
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
  samePoint,
  valid,
  bad,
} from "./plot";
import { Volume } from "./Volume";
import { Slice } from "./Slice";
import { Library, displayName, useCatalog } from "./Library";
import { Dialog, Guide, Splitter, useSelection } from "./Navigation";
import {
  type Boundary,
  BoundaryBar,
  distancePercent,
  inside,
  kinds,
  zoomBoundary,
} from "./Boundary";
import Reader from "./reader.worker?worker&inline";
import { Examples, type Story } from "./Examples";
import "./style.css";
import "./controls.css";
import "./examples.css";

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
function collectionFiles(bundle: string): File[] {
  return JSON.parse(bundle).map(
    ([name, s]: [string, string]) => new File([fromBase64(s)], name),
  );
}
const catalogData = document
  .getElementById("lsm-examples")
  ?.textContent?.trim();
const sampleFiles = catalogData ? collectionFiles(catalogData) : [];
const readFile = async (f: File) => read(await f.arrayBuffer(), f.name);
function App() {
  const [collection, setCollection] = useState<File[]>([]);
  const [library, openLibrary] = useState(false);
  const [active, setActive] = useState(0);
  const catalog = useCatalog(collection, active);
  const [guide, showGuide] = useState(false);
  const [examples, showExamples] = useState(false);
  const [back, saveReturn] = useState<() => void>();
  const [copyStatus, setCopyStatus] = useState("");
  const [compared, setCompared] = useState(-1);
  const ticket = useRef(0);
  const [map, setMap] = useState<MapData>();
  const [other, compare] = useState<MapData>();
  const [pinned, pin] = useState<Point>();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const selection = useSelection();
  const { q } = selection;
  const [boundary, setBoundary] = useState<Boundary>();
  const [preferred, prefer] = useState<Mode>("Answers");
  const [overlay, showOverlay] = useState(false);
  const [preferenceField, setField] = useState<ComparisonField>("Token IDs");
  const userView = useRef(false);
  const mode =
    overlay && other
      ? "Comparison"
      : preferred === "Thinking" && !map?.metadata.thinking
        ? "Answers"
        : preferred;
  const field =
    map && other
      ? preferenceField === "Token IDs" && !sameVocabulary(map, other)
        ? sameGrader(map, other)
          ? "Verdict"
          : "Final text"
        : preferenceField === "Verdict" && !sameGrader(map, other)
          ? "Final text"
          : preferenceField
      : preferenceField;
  function setMode(next: Mode) {
    userView.current = true;
    showOverlay(next === "Comparison");
    if (next !== "Comparison") prefer(next);
  }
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
  const searchField = useRef<HTMLInputElement>(null);
  const inspector = useRef<HTMLElement>(null);
  const [listOnly, showList] = useState(false);
  const [grade, setGrade] = useState("All");
  const [sort, sortAnswers] = useState("Share");
  const graded = useMemo(() => {
    const result: Record<string, number> = { Pass: 0, Fail: 0, Unrated: 0 };
    for (const a of map?.answers ?? []) result[gradeOf(a)]++;
    return result;
  }, [map]);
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
  const intervalIndex = changes.findIndex(
    (c) => c.start <= q[axis] && q[axis] < c.end,
  );
  const currentInterval = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    currentInterval.current?.scrollIntoView({ block: "nearest" });
  }, [intervalIndex, axis, map]);
  const visible = useMemo(() => {
    if (!map || !weights) return [];
    const term = search.trim().toLowerCase();
    const list = weights.ordered.filter((i) => {
      const a = map.answers[i - 1];
      return (
        (grade === "All" || gradeOf(a) === grade) &&
        (!term ||
          id(i).includes(term) ||
          asText(answerText(a, map.metadata)).toLowerCase().includes(term))
      );
    });
    if (sort === "ID") list.sort((a, b) => a - b);
    if (sort === "Longest" || sort === "Shortest") {
      const direction = sort === "Longest" ? -1 : 1;
      list.sort(
        (a, b) =>
          direction *
          (map.answers[a - 1].ids.length - map.answers[b - 1].ids.length),
      );
    }
    return list;
  }, [map, weights, search, grade, sort]);
  const answerList = useRef<HTMLDivElement>(null);
  useEffect(() => {
    more(50);
    answerList.current?.scrollTo(0, 0);
  }, [map, search, grade, sort]);
  function changed(point: Point) {
    setBoundary((b) => (b && inside(b, point) ? b : undefined));
    setError("");
  }
  function choose(point: Point) {
    selection.select(point);
    changed(point);
  }
  function travel(forward: boolean) {
    const point = selection.travel(forward);
    if (point) changed(point);
  }
  function selectAnswer(i: number) {
    if (!map || !weights) return;
    const r = weights.centers[i] * 7;
    choose(
      dims.map(
        (j) =>
          map.rows[r + 2 * j] +
          Math.floor((map.rows[r + 2 * j + 1] - map.rows[r + 2 * j] - 1) / 2),
      ) as Point,
    );
    showList(false);
    inspector.current?.scrollTo(0, 0);
  }
  function inspectBoundary(
    data: MapData,
    ref: Point,
    kind: number,
    s: ReturnType<typeof nearest>,
  ) {
    if (!s?.best?.label || s.upper === null || !labelOf(data, ref)) return;
    const probe = zoomBoundary(data, ref, s.best.q, kind, s.exact, s.upper);
    setView("2D");
    showOverlay(false);
    prefer(kind === 1 ? "Correctness" : "Answers");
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
  function removeComparison() {
    compare(undefined);
    setCompared(-1);
    showOverlay(false);
  }
  async function load(
    source: ArrayBuffer | File,
    name: string,
    comparison = false,
  ) {
    const request = ++ticket.current;
    setError("");
    setLoading(true);
    try {
      if (source instanceof File && source.size > 536870912)
        throw Error(
          "Browser limit is 512 MiB. Use lsm inspect for larger maps.",
        );
      const buf = source instanceof File ? await source.arrayBuffer() : source;
      if (request !== ticket.current) return false;
      const data = await read(buf, name);
      if (request !== ticket.current) return false;
      if (comparison && map) {
        if (!compatible(map, data))
          throw Error(
            "These maps have different axes. Choose a map with the same temperature, top-p and min-p values.",
          );
        pin(undefined);
        setBoundary(undefined);
        compare(data);
        setCompared(-1);
        showOverlay(true);
      } else {
        pin(undefined);
        setBoundary(undefined);
        removeComparison();
        const aligned = map && compatible(map, data);
        const keepPoint =
          aligned && !samePoint(q, anchor(map.axes, map.metadata.anchor));
        setMap(data);
        const origin = keepPoint ? q : anchor(data.axes, data.metadata.anchor);
        selection.start(origin);
        if (!aligned) setClip([false, false, false]);
        isolate(false);
        if (
          !userView.current &&
          !keepPoint &&
          data.counts[0] * 100n > 99n * data.total &&
          labelOf(data, origin)
        ) {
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
    return load(f, f.name, comparison);
  }
  async function pickFiles(files: File[]) {
    if (files.length && (await open(files[0]))) {
      setCollection(files);
      setActive(0);
      saveReturn(undefined);
      filter("");
      showList(false);
      openLibrary(false);
      panel(null);
    }
  }
  function showStory(story: Story, maps: MapData[], label?: number) {
    if (!back && map && collection.some((f) => !sampleFiles.includes(f))) {
      saveReturn(() => () => {
        setMap(map);
        setCollection(collection);
        setActive(active);
        compare(other);
        setCompared(compared);
        showOverlay(overlay);
        setField(preferenceField);
        prefer(preferred);
        setGrade(grade);
        filter(search);
        sortAnswers(sort);
        setView(view);
        setAxis(axis);
        setBoundary(boundary);
        selection.start(q);
        pin(pinned);
        setClip(clip);
        setOrdinal(ordinal);
        isolate(isolated);
        saveReturn(undefined);
      });
    }
    const data = maps[0];
    showList(false);
    const origin = anchor(data.axes, data.metadata.anchor);
    const files =
      story.view === "all"
        ? sampleFiles
        : story.files.map((n) =>
            sampleFiles.find((f) => f.name === n + ".lsmap")!,
          );
    setCollection(files);
    setActive(files.findIndex((f) => f.name === data.name));
    setMap(data);
    removeComparison();
    setClip([false, false, false]);
    isolate(false);
    setOrdinal(false);
    setBoundary(undefined);
    setError("");
    panel(null);
    pin(undefined);
    setGrade("All");
    filter("");
    sortAnswers("Share");
    setView(webgl ? "3D" : "2D");
    selection.start(origin);
    setMode("Answers");
    home((x) => x + 1);
    if (story.view === "boundary") {
      const nearestGrade = nearest(data, origin, true);
      inspectBoundary(data, origin, 1, nearestGrade);
      if (nearestGrade?.best?.label) {
        selection.start(nearestGrade.best.q);
        pin(origin);
      }
    } else if (story.view === "length") {
      setMode("Length");
      sortAnswers("Longest");
      if (label) {
        const row = labelWeights(data).centers[label] * 7;
        selection.start(
          dims.map(
            (j) =>
              data.rows[row + 2 * j] +
              Math.floor(
                (data.rows[row + 2 * j + 1] - data.rows[row + 2 * j] - 1) / 2,
              ),
          ) as Point,
        );
        if (window.innerWidth <= 950) panel("answer");
      }
    } else if (story.view === "timing") {
      showInfo(true);
    } else if (story.view === "compare" || story.view === "thinking") {
      compare(maps[1]);
      setCompared(1);
      showOverlay(true);
      setField("Verdict");
    } else if (story.view === "all") openLibrary(true);
    showExamples(false);
  }
  async function switchMap(index: number, comparison = false) {
    if (comparison && index === -1) {
      removeComparison();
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
        pickFiles(collectionFiles(bundle));
      } catch {
        setError("Invalid collection.");
        setLoading(false);
      }
    } else if (embedded)
      pickFiles([new File([fromBase64(embedded)], "Embedded map")]);
    else if (sampleFiles.length) pickFiles([sampleFiles[0]]);
    else {
      setError("No map attached. Open a local .lsmap file.");
      setLoading(false);
    }
  }, []);
  function changeView(next: "1D" | "2D" | "3D") {
    userView.current = true;
    setView(next);
    setBoundary(undefined);
    isolate(false);
  }
  function navigate(step: number) {
    const item = catalog.results[catalog.position + step];
    if (!loading && item) switchMap(item.i);
  }
  // Once the first map is visible its shortcuts must already use the current selection.
  useLayoutEffect(() => {
    function key(e: KeyboardEvent) {
      if (
        e.defaultPrevented ||
        e.ctrlKey ||
        e.metaKey ||
        e.isComposing ||
        document.querySelector("dialog[open]")
      )
        return;
      if (e.key === "Escape") {
        if (info) showInfo(false);
        else if (mobile) panel(null);
        else if (expanded) expand(false);
        else if (listOnly) showList(false);
        else if (boundary) setBoundary(undefined);
        else if (isolated) isolate(false);
        return;
      }
      if (
        info ||
        loading ||
        !map ||
        (e.target as HTMLElement)?.closest?.(
          "input,textarea,select,[contenteditable]",
        )
      )
        return;
      const k =
        e.code === "BracketLeft"
          ? "["
          : e.code === "BracketRight"
            ? "]"
            : e.code.startsWith("Key") && e.key.length === 1
              ? e.code.slice(3).toLowerCase()
              : e.key.toLowerCase();
      if (e.altKey) {
        if (k !== "arrowleft" && k !== "arrowright") return;
        travel(k === "arrowright");
      } else if (k === "?") showGuide(true);
      else if (k === "e" && sampleFiles.length) showExamples(true);
      else if (k === "l" && collection.length > 1) openLibrary(true);
      else if (k === "[") navigate(-1);
      else if (k === "]") navigate(1);
      else if (k === "a") setMode("Answers");
      else if (k === "v") setMode("Correctness");
      else if (k === "f") expand(!expanded);
      else if (k === "p" && !other && (selected || pinned))
        pin(pinned ? undefined : q);
      else if (k === "1" || k === "2" || (k === "3" && webgl))
        changeView(k === "1" ? "1D" : k === "2" ? "2D" : "3D");
      else if (k === "/") {
        expand(false);
        if (window.innerWidth <= 950) panel("answer");
        requestAnimationFrame(() => searchField.current?.focus());
      } else return;
      e.preventDefault();
    }
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });
  const answer = map?.answers[selected - 1];
  const meta = map?.metadata;
  const example = meta?.example;
  const label = displayName(
    example?.alias ||
      meta?.profile?.source?.id ||
      meta?.profile?.backend ||
      "Response map",
  );
  const [exporting, setExporting] = useState(false);
  const [includeText, setIncludeText] = useState(false);
  function exportMenu() {
    setIncludeText(false);
    setExporting(true);
  }
  const save = () => {
    if (!map) return;
    const result = (data: MapData, point: Point) => {
      const a = data.answers[labelOf(data, point) - 1];
      if (!a) return null;
      return includeText
        ? a
        : { tokens: a.ids.length, stop: a.stop, verdict: a.verdict };
    };
    download("selection.json", {
      file: includeText ? map.name : undefined,
      point: coord(map, q),
      coordinateOrder: ["temperature", "top_p", "min_p"],
      label: selected,
      answer: result(map, q),
      metadata: includeText
        ? map.metadata
        : {
            mode: map.metadata.mode,
            seed: map.metadata.seed,
            top_k: map.metadata.top_k,
            max_tokens: map.metadata.max_tokens,
          },
      domain: map.axes,
      ordinalBounds: Array.from(
        map.rows.slice(map.lookup(q) * 7, map.lookup(q) * 7 + 6),
      ),
      token: stable[0],
      verdict: stable[1],
      pinned: pinned && {
        point: coord(map, pinned),
        label: labelOf(map, pinned),
        answer: result(map, pinned),
      },
      comparison: other && {
        name: includeText ? other.name : undefined,
        mode: other.metadata.mode,
        seed: other.metadata.seed,
        field,
        answer: result(other, q),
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
    setExporting(false);
  };
  const sliceAxes = names.filter((_, k) => k !== axis);
  const copyTimer = useRef<number>(undefined);
  function copyPoint() {
    if (!map) return;
    const values = coord(map, q).map(number);
    async function copy() {
      try {
        await navigator.clipboard.writeText(values.join(","));
        setCopyStatus("Coordinates copied");
      } catch {
        setCopyStatus("Copy unavailable. Select the coordinates below.");
      }
      window.clearTimeout(copyTimer.current);
      copyTimer.current = window.setTimeout(() => setCopyStatus(""), 2200);
    }
    void copy();
  }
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
          <h1>
            <span>LLM </span>Sampling Maps
          </h1>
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
          {back && (
            <button
              className="action"
              disabled={loading}
              onClick={back}
              title="Return to my maps"
            >
              <ArrowLeft />
              <span>My maps</span>
            </button>
          )}
          {!!sampleFiles.length && (
            <button
              className="action example-button"
              aria-label="Examples"
              title="Recorded examples (E)"
              disabled={loading}
              onClick={() => showExamples(true)}
            >
              <BookOpen />
              <span>Examples</span>
            </button>
          )}
          <button
            className="icon guide-button"
            title="Map guide and shortcuts (?)"
            aria-label="Map guide and shortcuts"
            onClick={() => showGuide(true)}
          >
            <CircleHelp size={18} />
          </button>
          {map && (
            <>
              <button
                className={"action compare" + (other ? " on" : "")}
                onClick={() => {
                  if (other) {
                    removeComparison();
                  } else second.current?.click();
                }}
                title={other ? "Remove comparison" : "Compare maps"}
              >
                {other ? <X /> : <Columns2 />}
                <span>{other ? "End comparison" : "Compare"}</span>
              </button>
              <button
                className="action"
                onClick={exportMenu}
                title="Export selection as JSON"
              >
                <Download />
                <span>Export JSON</span>
              </button>
            </>
          )}
          <button className="primary" onClick={() => file.current?.click()}>
            <FolderOpen size={16} />
            Open map
          </button>
        </div>
      </header>
      {guide && <Guide close={() => showGuide(false)} />}
      {exporting && (
        <Dialog
          title="Export selection"
          closeLabel="Close export"
          close={() => setExporting(false)}
          className="selection-export"
        >
          <p>
            Save the current coordinates, lengths, verdicts and nearest changes
            as JSON. Includes pinned and compared results when present.
          </p>
          <label>
            <input
              type="checkbox"
              checked={includeText}
              onChange={(e) => setIncludeText(e.target.checked)}
            />
            Include full responses, token IDs and metadata
          </label>
          <p>
            {includeText
              ? "The file can contain reasoning, filenames, prompt details and generated code. Review it before sharing."
              : "Response text, token IDs, filenames and raw metadata will be omitted."}
          </p>
          <button className="primary" onClick={save}>
            <Download size={15} />
            Download JSON
          </button>
        </Dialog>
      )}
      {examples && (
        <Examples
          files={sampleFiles}
          load={readFile}
          choose={showStory}
          close={() => showExamples(false)}
        />
      )}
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
            disabled={loading || catalog.position <= 0}
            onClick={() => navigate(-1)}
          >
            <ChevronLeft />
          </button>
          <span className="position">
            {catalog.position < 0 ? "–" : catalog.position + 1} /{" "}
            {catalog.results.length}
          </span>
          <button
            className="icon"
            title="Next map"
            disabled={loading || catalog.position + 1 >= catalog.results.length}
            onClick={() => navigate(1)}
          >
            <ChevronRight />
          </button>
          <select
            aria-label="Active map"
            disabled={loading}
            value={active}
            onChange={(e) => switchMap(+e.target.value)}
          >
            {catalog.position < 0 && (
              <option value={active}>
                {collection[active]?.name} (outside filter)
              </option>
            )}
            {catalog.results.map(({ i }) => (
              <option key={i} value={i}>
                {collection[i].name}
              </option>
            ))}
          </select>
          {catalog.filtered && (
            <button
              className="filtered"
              onClick={catalog.reset}
              title="Show all maps in original order"
              aria-label="Reset library filters"
            >
              <ListFilter size={14} />
              <span>Filtered</span>
              <X size={12} />
            </button>
          )}
          {other && compared >= 0 && map && (
            <button
              className="icon swap"
              title="Swap active and comparison maps"
              onClick={() => {
                setMap(other);
                compare(map);
                setActive(compared);
                setCompared(active);
                setBoundary(undefined);
                pin(undefined);
              }}
            >
              <ArrowLeftRight size={16} />
            </button>
          )}
          <select
            aria-label="Compare with another map"
            disabled={loading}
            value={compared}
            onChange={(e) => switchMap(+e.target.value, true)}
          >
            <option value={-1}>
              {other && compared < 0 ? other.name : "Compare with…"}
            </option>
            {collection.map((f, i) => (
              <option
                key={i}
                disabled={
                  i === active ||
                  (!!catalog.original &&
                    !!catalog.items[i]?.summary &&
                    catalog.original.axes !== catalog.items[i].summary?.axes)
                }
                value={i}
              >
                {f.name}
                {i !== active &&
                catalog.original &&
                catalog.items[i]?.summary &&
                catalog.original.axes !== catalog.items[i].summary?.axes
                  ? " · Different axes"
                  : ""}
              </option>
            ))}
          </select>
        </div>
      )}
      {library && (
        <Library
          catalog={catalog}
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
              <button className="close-drawer" onClick={() => panel(null)}>
                Close parameters <X size={16} />
              </button>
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
                    drag={selection.drag}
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
                      onClick={() => changeView(v)}
                    >
                      {[<Box />, <SquareStack />, <ScanLine />][i]}
                      {v}
                    </button>
                  ))}
                </div>
                <div className="colorby">
                  <ChartNoAxesColumn size={15} />
                  <span>Color by</span>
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
                    disabled={!selection.canBack}
                    className="icon"
                    title="Previous point (Alt + Left)"
                    onClick={() => travel(false)}
                  >
                    <Undo2 />
                  </button>
                  <button
                    disabled={!selection.canNext}
                    className="icon"
                    title="Next point (Alt + Right)"
                    onClick={() => travel(true)}
                  >
                    <Redo2 />
                  </button>
                  <span className="tool-rule" />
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
                    <div className="between">
                      <h3>{names[axis]} intervals</h3>
                      <div className="flex step-interval">
                        <button
                          className="icon"
                          title="Previous interval"
                          disabled={intervalIndex <= 0}
                          onClick={() =>
                            update(axis, changes[intervalIndex - 1].end - 1)
                          }
                        >
                          <ChevronLeft />
                        </button>
                        <span>
                          {format(intervalIndex + 1)} / {format(changes.length)}
                        </span>
                        <button
                          className="icon"
                          title="Next interval"
                          disabled={intervalIndex + 1 >= changes.length}
                          onClick={() =>
                            update(axis, changes[intervalIndex + 1].start)
                          }
                        >
                          <ChevronRight />
                        </button>
                      </div>
                    </div>
                    <p>
                      At the selected {sliceAxes[0].toLowerCase()} and{" "}
                      {sliceAxes[1].toLowerCase()}
                    </p>
                    <div className="strip">
                      {changes.map((c, i) => (
                        <button
                          key={i}
                          title={id(c.label)}
                          aria-label={
                            "Interval " + (i + 1) + " · " + id(c.label)
                          }
                          aria-pressed={i === intervalIndex}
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
                          ref={
                            i === intervalIndex ? currentInterval : undefined
                          }
                          aria-current={
                            i === intervalIndex ? "true" : undefined
                          }
                          className={
                            "interval-row " +
                            (i === intervalIndex ? "active" : "")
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
              <Legend
                plot={plot}
                ordered={weights.ordered}
                shares={weights.shares}
                select={selectAnswer}
              />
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
                <button
                  className="icon"
                  title="Copy coordinates"
                  onClick={copyPoint}
                >
                  {copyStatus === "Coordinates copied" ? (
                    <CheckCheck />
                  ) : (
                    <Clipboard />
                  )}
                </button>
                {copyStatus && (
                  <span role="status" className="copied">
                    {copyStatus}
                  </span>
                )}
              </div>
              <Splitter />
            </main>
            <aside
              ref={inspector}
              className={
                "right " +
                (mobile === "answer" ? "open" : "") +
                (listOnly ? " list-only" : "")
              }
            >
              <button className="close-drawer" onClick={() => panel(null)}>
                Close inspector <X size={16} />
              </button>
              <div className="section inspector">
                <div className="between">
                  <h2>Inspector</h2>
                  <button
                    className="inline-action"
                    onClick={() => showList(true)}
                    title="Show the full list of answers"
                  >
                    Answers <b>{format(map.answers.length)}</b>
                    <ChevronDown size={14} />
                  </button>
                  <button
                    className="icon"
                    title="Export selection"
                    onClick={exportMenu}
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
                        if (s?.best) {
                          choose(s.best.q);
                          panel(null);
                        }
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
                {listOnly && (
                  <button
                    className="inline-action back-inspector"
                    onClick={() => showList(false)}
                  >
                    <ArrowLeft size={14} /> Back to inspector
                  </button>
                )}
                <div className="between">
                  <h2>
                    Answers{" "}
                    <strong>
                      {visible.length === map.answers.length
                        ? format(map.answers.length)
                        : format(visible.length) +
                          " / " +
                          format(map.answers.length)}
                    </strong>
                  </h2>
                  <label className="answer-sort">
                    <ArrowUpDown size={13} />
                    <select
                      aria-label="Sort answers"
                      value={sort}
                      onChange={(e) => sortAnswers(e.target.value)}
                    >
                      <option>Share</option>
                      <option>Longest</option>
                      <option>Shortest</option>
                      <option>ID</option>
                    </select>
                  </label>
                </div>
                {(graded.Pass + graded.Fail > 0 || grade !== "All") && (
                  <div
                    className="grade-filter"
                    role="group"
                    aria-label="Filter answers by verdict"
                  >
                    {["All", "Pass", "Fail", "Unrated"]
                      .filter((g) => g === "All" || graded[g] || grade === g)
                      .map((g) => (
                        <button
                          key={g}
                          aria-pressed={g === grade}
                          onClick={() => setGrade(g)}
                        >
                          {g}
                          {g !== "All" && <b>{format(graded[g])}</b>}
                        </button>
                      ))}
                  </div>
                )}
                <label className="search">
                  <Search size={15} />
                  <input
                    aria-label="Search answers"
                    ref={searchField}
                    placeholder="Search output or #ID"
                    value={search}
                    onKeyDown={(e) => {
                      if (e.key === "Escape" && search) {
                        e.stopPropagation();
                        filter("");
                      }
                      if (
                        e.key === "Enter" &&
                        visible.length &&
                        !e.nativeEvent.isComposing
                      )
                        selectAnswer(visible[0]);
                    }}
                    onChange={(e) => {
                      filter(e.target.value);
                      more(50);
                    }}
                  />
                  {search ? (
                    <button
                      aria-label="Clear answer search"
                      onClick={() => filter("")}
                    >
                      <X size={14} />
                    </button>
                  ) : (
                    <kbd>/</kbd>
                  )}
                </label>
                <div className="between table-header">
                  <span>Output</span>
                  <span title="Numerical volume fraction, uniform weighting for grid axes">
                    {sort === "Longest" || sort === "Shortest"
                      ? "Tokens"
                      : "Share"}
                  </span>
                </div>
                <div className="answers" ref={answerList}>
                  {visible.slice(0, limit).map((i) => {
                    const a = map.answers[i - 1];
                    return (
                      <button
                        key={i}
                        aria-pressed={i === selected}
                        title={
                          id(i) + " · " + answerText(a, meta).slice(0, 200)
                        }
                        onClick={() => selectAnswer(i)}
                      >
                        <span
                          style={{ background: colors[i] }}
                          className="dot"
                        />
                        <span className="answer-num">{id(i)}</span>
                        <span className="snippet">
                          {asText(answerText(a, meta))}
                        </span>
                        {a.verdict === "pass" && (
                          <CheckCircle2
                            aria-label="Pass"
                            size={14}
                            color={valid}
                          />
                        )}
                        {a.verdict === "fail" && (
                          <XCircle aria-label="Fail" size={14} color={bad} />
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
                          {sort === "Longest" || sort === "Shortest"
                            ? format(a.ids.length) + " t"
                            : weights.shares[i] > 0 &&
                                weights.shares[i] < 0.0001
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
                    <div className="muted empty-results">
                      {map.answers.length
                        ? "No matching answers"
                        : "No completed trajectories yet."}
                      {(grade !== "All" || search) && (
                        <button
                          className="text-button"
                          onClick={() => {
                            setGrade("All");
                            filter("");
                          }}
                        >
                          Clear filters
                        </button>
                      )}
                    </div>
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
            <Dialog
              title="Map metadata"
              className="profile-modal"
              closeLabel="Close metadata"
              close={() => showInfo(false)}
            >
              <Execution
                meta={meta}
                partial={map.counts[0] > 0n}
                answers={map.answers}
              />
              <p>
                Each region includes both listed end values. The share uses
                numerical width for binary32 ranges and equal weights for grid
                coordinates.
              </p>
              <details open={!meta.stats?.depths}>
                <summary>Raw metadata</summary>
                <pre>{JSON.stringify(meta, null, 2)}</pre>
              </details>
            </Dialog>
          )}
        </>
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
