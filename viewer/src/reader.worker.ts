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
async function read(buffer: ArrayBuffer): Promise<Parsed> {
  const data = new Uint8Array(buffer);
  check(
    data.length >= 44 && utf8.decode(data.subarray(0, 8)) === "LSMAP001",
    "Expected a version 1 .lsmap file",
  );
  const size = new DataView(buffer).getUint32(8, true);
  check(
    size > 0 && size <= 8388608 && 44 + size <= data.length,
    "Invalid directory length",
  );
  const directory = data.subarray(44, 44 + size);
  check(
    (await sha(directory)) === hex(data.subarray(12, 44)),
    "Directory checksum mismatch",
  );
  const blocks = JSON.parse(utf8.decode(directory));
  check(Array.isArray(blocks) && blocks.length > 0, "Missing block directory");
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
            v >= [0x3f000000, 1, 0][i] &&
            v <= (i === 0 ? 0x3fc00000 : 0x3f800000) &&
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
    const result = await read(e.data);
    self.postMessage({ result }, { transfer: [result.buffer] });
  } catch (err) {
    self.postMessage({
      error: err instanceof Error ? err.message : "Could not read the file",
    });
  }
};
