import { decompress } from "fzstd";
import {
  type Axis,
  type Answer,
  type Parsed,
  fields,
  len,
  native,
} from "./data";

function check(x: unknown, msg: string): asserts x {
  if (!x) throw new Error(msg);
}
const utf8 = new TextDecoder("utf-8", { fatal: true });
const hex = (bytes: Uint8Array) =>
  Array.from(bytes, (v) => v.toString(16).padStart(2, "0")).join("");
const sha = async (b: Uint8Array) =>
  hex(new Uint8Array(await crypto.subtle.digest("SHA-256", b.slice())));
function inflate(bytes: Uint8Array, n: number) {
  const flags = bytes[4],
    single = !!(flags & 32),
    size = flags >> 6;
  check(
    bytes.length >= 6 &&
      new DataView(bytes.buffer, bytes.byteOffset).getUint32(0, true) ===
        0xfd2fb528 &&
      !(flags & 11),
    "Invalid Zstandard header",
  );
  const begin = single ? 5 : 6,
    count = size ? 1 << size : Number(single);
  check(count > 0 && count <= 4, "Unsupported Zstandard size");
  let total = size === 1 ? 256 : 0;
  for (let j = 0; j < count; j++) total += bytes[begin + j] * 2 ** (j * 8);
  check(total === n, "Invalid frame size");
  return decompress(bytes, new Uint8Array(n));
}
function directorySize(data: Uint8Array) {
  check(
    data.length >= 44 && utf8.decode(data.subarray(0, 8)) === "LSMAP001",
    "Expected a version 1 .lsmap file",
  );
  const size = new DataView(
    data.buffer,
    data.byteOffset,
    data.byteLength,
  ).getUint32(8, true);
  check(
    size > 0 && size <= 8388608 && 44 + size <= data.length,
    "Invalid directory length",
  );
  return size;
}
async function blocksOf(data: Uint8Array, size: number) {
  const directory = data.subarray(44, 44 + size);
  check(
    (await sha(directory)) === hex(data.subarray(12, 44)),
    "Directory checksum mismatch",
  );
  const blocks = JSON.parse(utf8.decode(directory));
  check(Array.isArray(blocks) && blocks.length > 0, "Missing block directory");
  return blocks;
}

async function previewDirectory(file: File) {
  const head = await file.slice(0, 44).arrayBuffer();
  check(head.byteLength === 44, "Invalid map header");
  const length = new DataView(head).getUint32(8, true);
  check(
    length <= 8388608 && length + 44 <= file.size,
    "Invalid directory size",
  );
  const data = new Uint8Array(await file.slice(0, 44 + length).arrayBuffer());
  const entries = await blocksOf(data, directorySize(data));
  return { entries, offset: 44 + length };
}

// Index outcomes only on request. Check the answer blocks and discard all text and IDs.
async function outcomes(file: File) {
  const { entries, offset } = await previewDirectory(file);
  const facts = { pass: 0, fail: 0, unrated: 0, capped: 0, longest: 0 };
  let bytes = 0;
  for (const entry of entries) {
    if (entry.kind !== "answers") continue;
    check(
      [entry.offset, entry.size, entry.raw].every(Number.isSafeInteger) &&
        entry.offset >= 0 &&
        entry.size > 0 &&
        entry.raw > 0 &&
        offset + entry.offset + entry.size <= file.size &&
        ["raw", "zstd"].includes(entry.codec),
      "Invalid preview entry",
    );
    bytes += Math.max(entry.size, entry.raw);
    check(bytes <= 32 * 1024 * 1024, "Answers too large for a preview");
    const start = offset + entry.offset;
    let data: Uint8Array = new Uint8Array(
      await file.slice(start, start + entry.size).arrayBuffer(),
    );
    if (entry.codec === "zstd") data = inflate(data, entry.raw);
    check(
      data.length === entry.raw && (await sha(data)) === entry.sha256,
      "Invalid answer block",
    );
    const answers = JSON.parse(utf8.decode(data));
    check(Array.isArray(answers), "Invalid answers");
    for (const answer of answers) {
      check(
        Array.isArray(answer.ids) && answer.ids.length > 0,
        "Invalid token list",
      );
      facts.longest = Math.max(facts.longest, answer.ids.length);
      if (answer.stop === "limit") facts.capped++;
      if (answer.verdict === "pass") facts.pass++;
      else if (answer.verdict === "fail") facts.fail++;
      else facts.unrated++;
    }
  }
  return facts;
}

async function describe(file: File) {
  const { entries, offset } = await previewDirectory(file);
  const info = entries[0];
  check(
    info.kind === "manifest" &&
      info.offset === 0 &&
      ["raw", "zstd"].includes(info.codec) &&
      Number.isSafeInteger(info.raw) &&
      info.raw > 0 &&
      info.raw <= 16777216 &&
      Number.isSafeInteger(info.size) &&
      info.size > 0 &&
      info.size <= 18874368 &&
      offset + info.size <= file.size,
    "Manifest too large for preview",
  );
  let bytes: Uint8Array = new Uint8Array(
    await file.slice(offset, offset + info.size).arrayBuffer(),
  );
  if (info.codec === "zstd") bytes = inflate(bytes, info.raw);
  check(
    bytes.byteLength === info.raw && (await sha(bytes)) === info.sha256,
    "Invalid manifest block",
  );
  const m = JSON.parse(utf8.decode(bytes));
  const meta = m.metadata;
  const summary = m.summary;
  check(
    m.format === 1 &&
      ["strict", "fast"].includes(meta?.mode) &&
      [summary.answers, summary.regions].every(Number.isSafeInteger) &&
      typeof summary.complete === "boolean" &&
      typeof summary.points === "string" &&
      /^[0-9]{1,39}$/.test(summary.points),
    "Missing summary",
  );
  const axes = await sha(
    new TextEncoder().encode(JSON.stringify(fields.map((k) => m.domain[k]))),
  );
  const text = (s: unknown) => (typeof s === "string" ? s.slice(0, 160) : "");
  const integer = (n: unknown) => (Number.isSafeInteger(n) ? n : undefined);
  return {
    model: text(meta.example?.alias) || text(meta.profile?.backend),
    task: text(meta.example?.task),
    question: text(meta.example?.question),
    prompt: text(meta.prompt_sha256),
    mode: meta.mode,
    seed: integer(meta.seed),
    limit: integer(meta.max_tokens),
    thinking: typeof meta.thinking === "boolean" ? meta.thinking : null,
    answers: summary.answers,
    regions: summary.regions,
    complete: summary.complete,
    points: summary.points,
    axes,
  };
}

async function read(buffer: ArrayBuffer): Promise<Parsed> {
  const data = new Uint8Array(buffer);
  const size = directorySize(data);
  const blocks = await blocksOf(data, size);
  const answers: Answer[] = [];
  let totalBytes = 0,
    base = 44 + size,
    offset = 0,
    n = 0;
  for (const [i, b] of blocks.entries()) {
    check(
      Number.isSafeInteger(b.size) &&
        Number.isSafeInteger(b.raw) &&
        b.offset === offset &&
        b.raw > 0 &&
        b.raw <= 268435456 &&
        b.size > 0 &&
        base + offset + b.size <= data.length &&
        ["raw", "zstd"].includes(b.codec),
      "Invalid block",
    );
    check(
      i === 0 ? b.kind === "manifest" : ["answers", "regions"].includes(b.kind),
      "Invalid block type",
    );
    if (b.kind === "regions") {
      check(b.raw % 28 === 0, "Invalid region size");
      n += b.raw / 28;
    }
    totalBytes += b.raw;
    offset += b.size;
  }
  check(
    base + offset === data.length &&
      totalBytes <= 536870912 &&
      n > 0 &&
      n <= 4000000,
    "Truncated map or browser size limit exceeded",
  );
  const wasm = await native(),
    start = wasm.base();
  const needed = start + n * 72 - wasm.memory.buffer.byteLength;
  if (needed > 0) wasm.memory.grow(Math.ceil(needed / 65536));
  let manifest;
  let cursor = start;
  const raw = new Uint8Array(wasm.memory.buffer);
  for (const b of blocks) {
    let block: Uint8Array = data.subarray(
      base + b.offset,
      base + b.offset + b.size,
    );
    if (b.codec === "zstd") block = inflate(block, b.raw);
    check(
      block.length === b.raw && (await sha(block)) === b.sha256,
      "Block checksum mismatch",
    );
    if (b.kind === "regions") {
      raw.set(block, cursor);
      cursor += b.raw;
    } else if (b.kind === "manifest") manifest = JSON.parse(utf8.decode(block));
    else {
      const payload = JSON.parse(utf8.decode(block));
      check(Array.isArray(payload), "Invalid answer collection");
      for (const a of payload) {
        check(
          typeof a.text === "string" &&
            Array.isArray(a.ids) &&
            a.ids.length > 0 &&
            a.ids.every(
              (x: number) => Number.isInteger(x) && x >= 0 && x < 2 ** 31,
            ) &&
            ["eog", "limit"].includes(a.stop) &&
            [
              null,
              undefined,
              "pass",
              "fail",
              "error",
              "timeout",
              "ungraded",
            ].includes(a.verdict),
          "Invalid answer",
        );
        answers.push(a);
      }
    }
  }
  check(
    manifest?.format === 1 &&
      ["strict", "fast"].includes(manifest.metadata?.mode),
    "Invalid manifest",
  );
  const axes: Axis[] = fields.map((k) => manifest.domain[k]);
  for (const [i, a] of axes.entries()) {
    const seq = a.grid ?? a.range;
    check(
      !!a.grid !== !!a.range &&
        Array.isArray(seq) &&
        seq.length > 0 &&
        (!a.range || seq.length === 2) &&
        seq.every(
          (v, j) =>
            Number.isInteger(v) &&
            v >= [0, 1, 0][i] &&
            v <= (i === 0 ? 0x7f7fffff : 0x3f800000) &&
            (j === 0 || (a.grid ? v > seq[j - 1] : v >= seq[j - 1])),
        ),
      "Invalid coordinate axis",
    );
  }
  const lengths = axes.map(len);
  const total = lengths.reduce((p, v) => p * BigInt(v), 1n);
  const counts = Array<bigint>(answers.length + 1).fill(0n);
  const rows = new Uint32Array(wasm.memory.buffer, start, n * 7);
  for (let p = 0; p < rows.length; p += 7) {
    const l = rows[p + 6];
    check(l < counts.length, "Invalid answer reference");
    let mass = 1n;
    for (let d = 0; d < 3; d++) {
      const lo = rows[p + d * 2],
        hi = rows[p + d * 2 + 1];
      check(lo < hi && hi <= lengths[d], "Box outside domain");
      mass *= BigInt(hi - lo);
    }
    counts[l] += mass;
  }
  check(
    counts.reduce((a, b) => a + b) === total &&
      counts.slice(1).every((x) => x > 0n),
    "Invalid coverage",
  );
  check(
    manifest.summary?.points === String(total) &&
      manifest.summary?.unknown === String(counts[0]) &&
      manifest.summary?.answers === answers.length &&
      manifest.summary?.regions === n,
    "Summary mismatch",
  );
  const frontier = manifest.metadata.frontier_lcp;
  if (frontier !== undefined) {
    check(
      manifest.metadata.mode === "strict" &&
        Array.isArray(frontier) &&
        frontier.length > 0 &&
        frontier.length <= n,
      "Invalid prefix evidence",
    );
    let end = 0;
    let unknown = 0n;
    for (const run of frontier) {
      check(
        Array.isArray(run) && run.length === 4 && run.every(Number.isInteger),
        "Invalid prefix descriptor",
      );
      const [a, b, id, h] = run;
      check(
        end <= a &&
          a < b &&
          b <= n &&
          id >= 1 &&
          id <= answers.length &&
          h >= 0 &&
          h < answers[id - 1].ids.length,
        "Invalid prefix reference",
      );
      for (let i = a; i < b; i++) {
        const k = i * 7;
        check(rows[k + 6] === 0, "Prefix overlaps an answer");
        unknown +=
          BigInt(rows[k + 1] - rows[k]) *
          BigInt(rows[k + 3] - rows[k + 2]) *
          BigInt(rows[k + 5] - rows[k + 4]);
      }
      end = b;
    }
    check(unknown === counts[0], "Incomplete prefix evidence");
  }
  const nodes = wasm.index(n);
  check(nodes > 0, "Overlapping parameter regions");
  const compact = wasm.memory.buffer.slice(0, start + n * 32 + nodes * 40);
  return {
    axes,
    answers,
    metadata: manifest.metadata,
    counts,
    total,
    n,
    nodes,
    offset: start,
    buffer: compact,
  };
}
self.onmessage = async (e) => {
  try {
    if (Array.isArray(e.data?.catalog)) {
      const files: File[] = e.data.catalog;
      const count = e.data.outcomes ? 2 : 8;
      for (let i = 0; i < files.length; i += count) {
        const batch = await Promise.all(
          files
            .slice(i, i + count)
            .map((f) =>
              (e.data.outcomes ? outcomes(f) : describe(f)).catch(() => null),
            ),
        );
        self.postMessage({ offset: i, batch });
      }
      self.postMessage({ complete: true });
      return;
    }
    const result = await read(e.data);
    self.postMessage({ result }, { transfer: [result.buffer] });
  } catch (err) {
    self.postMessage({
      error: err instanceof Error ? err.message : "Could not read the file",
    });
  }
};
