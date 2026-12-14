import { useEffect, useRef } from "react";
import { type Point, at, edge, indexAt, names, number, ratio } from "./data";
import { type Plot, type Piece } from "./plot";

export function Slice({
  plot,
  boxes,
  fixed,
  onSelect,
}: {
  plot: Plot;
  boxes: Piece[];
  fixed: number;
  onSelect: (p: Point) => void;
}) {
  const element = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = element.current!;
    const ctx = canvas.getContext("2d")!;
    const { q, map, ordinal } = plot;
    const [x, y] = [0, 1, 2].filter((i) => i !== fixed);
    const a = map.axes[x],
      b = map.axes[y];
    const ox = 70,
      oy = 28;
    let w = 0,
      h = 0;
    const draw = () => {
      const W = canvas.clientWidth,
        H = canvas.clientHeight,
        scale = Math.min(2, window.devicePixelRatio);
      canvas.width = W * scale;
      canvas.height = H * scale;
      ctx.scale(scale, scale);
      w = Math.max(1, W - ox - 36);
      h = Math.max(1, H - oy - 76);
      const plane = ratio(map.axes[fixed], q[fixed], ordinal);
      for (const r of boxes) {
        if (r.low[fixed] > plane || r.high[fixed] < plane) continue;
        const base = r.row * 7 + 2 * fixed;
        if (!(map.rows[base] <= q[fixed] && q[fixed] < map.rows[base + 1]))
          continue;
        const l = ox + w * r.low[x],
          t = oy + h * (1 - r.high[y]),
          width = w * (r.high[x] - r.low[x]),
          height = h * (r.high[y] - r.low[y]);
        ctx.fillStyle = r.color;
        ctx.fillRect(l, t, width + 0.25, height + 0.25);
        if (width > 4 && height > 4) {
          ctx.strokeStyle = "rgba(13,40,65,.2)";
          ctx.strokeRect(l, t, width, height);
        }
      }
      ctx.fillStyle = "#526277";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.font = "11px 'IBM Plex Mono',monospace";
      const n = W < 480 ? 4 : 6;
      for (let j = 0; j <= n; j++) {
        const f = j / n;
        const val = (v: number) => String(+v.toPrecision(3));
        ctx.fillText(
          val(at(a, indexAt(a, f, ordinal))),
          ox + f * w,
          oy + h + 20,
        );
        ctx.textAlign = "right";
        ctx.fillText(
          val(at(b, indexAt(b, f, ordinal))),
          ox - 10,
          oy + (1 - f) * h,
        );
        ctx.textAlign = "center";
      }
      ctx.font = "bold 13px Manrope,sans-serif";
      ctx.fillText(names[x], ox + w / 2, H - 20);
      ctx.save();
      ctx.translate(14, oy + h / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText(names[y], 0, 0);
      ctx.restore();
      const px = ox + ratio(a, q[x], ordinal) * w,
        py = oy + (1 - ratio(b, q[y], ordinal)) * h;
      ctx.strokeStyle = "#fff";
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(px, oy);
      ctx.lineTo(px, oy + h);
      ctx.moveTo(ox, py);
      ctx.lineTo(ox + w, py);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(px, py, 6, 0, Math.PI * 2);
      ctx.lineWidth = 2;
      ctx.strokeStyle = "white";
      ctx.fillStyle = "#172834";
      ctx.fill();
      ctx.stroke();
    };
    const pick = (e: PointerEvent) => {
      const rect = canvas.getBoundingClientRect();
      const nx = (e.clientX - rect.left - ox) / w,
        ny = 1 - (e.clientY - rect.top - oy) / h;
      if (nx < 0 || nx > 1 || ny < 0 || ny > 1) return;
      const next = [...q] as Point;
      next[x] = indexAt(a, nx, ordinal);
      next[y] = indexAt(b, ny, ordinal);
      onSelect(next);
    };
    canvas.addEventListener("pointerdown", pick);
    const ob = new ResizeObserver(draw);
    ob.observe(canvas);
    draw();
    return () => {
      ob.disconnect();
      canvas.removeEventListener("pointerdown", pick);
    };
  }, [plot, boxes, fixed, onSelect]);
  return (
    <canvas
      aria-label={`Two-dimensional slice at ${names[fixed]} = ${number(at(plot.map.axes[fixed], plot.q[fixed]))}`}
      ref={element}
      className="slice"
    />
  );
}
