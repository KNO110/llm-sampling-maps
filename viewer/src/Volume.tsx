import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { type Point, dims, indexAt, names, ratio, tick } from "./data";
import { type Plot, type Piece, locate, pointTip } from "./plot";

type Props = {
  plot: Plot;
  boxes: Piece[];
  perspective: boolean;
  opacity: number;
  reset: number;
  onSelect: (p: Point) => void;
  onFallback: () => void;
};
const size = [2.5, 2.1, 1.9];
const vec = (t: number, p: number, m: number) =>
  new THREE.Vector3(
    (t - 0.5) * size[0],
    (m - 0.5) * size[2],
    (p - 0.5) * size[1],
  );
const origin = new THREE.Vector3();
type Camera = THREE.OrthographicCamera | THREE.PerspectiveCamera;

class Stage {
  renderer: THREE.WebGLRenderer;
  scene = new THREE.Scene();
  camera: Camera;
  controls: OrbitControls;
  markers: HTMLDivElement;
  tip: HTMLDivElement;
  guide = document.createElement("div");
  surface?: THREE.InstancedMesh;
  lines?: THREE.LineSegments;
  geometry = new THREE.BoxGeometry();
  material = new THREE.MeshStandardMaterial({ roughness: 0.84, metalness: 0 });
  outline = new THREE.LineBasicMaterial({
    color: 0x192f4a,
    transparent: true,
    opacity: 0.25,
  });
  gridMaterial = new THREE.LineBasicMaterial({
    color: 0x95a6bd,
    transparent: true,
    opacity: 0.44,
  });
  grid = new THREE.LineSegments(new THREE.BufferGeometry(), this.gridMaterial);
  ray = new THREE.Raycaster();
  observer: ResizeObserver;
  width = 0;
  height = 0;
  props: Props;
  start = [0, 0];
  shown: Piece[] = [];
  host: HTMLDivElement;
  constructor(host: HTMLDivElement, p: Props) {
    this.host = host;
    this.props = p;
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      preserveDrawingBuffer: true,
      powerPreference: "low-power",
    });
    const canvas = this.renderer.domElement;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    host.appendChild(canvas);
    this.camera = p.perspective
      ? new THREE.PerspectiveCamera(29, 1, 0.05, 60)
      : new THREE.OrthographicCamera(-2, 2, 2, -2, 0.05, 70);
    this.controls = new OrbitControls(this.camera, canvas);
    Object.assign(this.controls, {
      enableDamping: false,
      minZoom: 0.42,
      maxZoom: 18,
      minDistance: 1.75,
      maxDistance: 27,
      minPolarAngle: 0.1,
      maxPolarAngle: Math.PI - 0.15,
      screenSpacePanning: true,
      rotateSpeed: 0.7,
      zoomSpeed: 0.85,
    });
    this.markers = document.createElement("div");
    this.markers.className = "axis-labels";
    this.tip = document.createElement("div");
    this.tip.className = "hover-tip";
    this.tip.hidden = true;
    this.guide.className = "point-guide";
    host.append(this.markers, this.tip, this.guide);
    this.scene.add(new THREE.AmbientLight(0xffffff, 1.72));
    const key = new THREE.DirectionalLight(0xffffff, 2.12);
    key.position.set(-3, 6, 4);
    this.scene.add(key);
    const rim = new THREE.DirectionalLight(0xc8e6ff, 0.42);
    rim.position.set(1, 0, -1);
    this.scene.add(rim);
    const points = [];
    for (let i = 0; i <= 12; i++) {
      const v = -0.12 + (i * 1.24) / 12;
      points.push(
        vec(-0.12, v, -0.015),
        vec(1.12, v, -0.015),
        vec(v, -0.12, -0.015),
        vec(v, 1.12, -0.015),
      );
    }
    this.grid.geometry.setFromPoints(points);
    this.scene.add(this.grid);
    this.observer = new ResizeObserver(this.resize);
    this.observer.observe(host);
    this.controls.addEventListener("change", this.draw);
    this.controls.addEventListener("start", this.hide);
    canvas.addEventListener("pointerdown", this.down);
    canvas.addEventListener("pointerup", this.up);
    canvas.addEventListener("pointermove", this.move);
    canvas.addEventListener("pointerleave", this.hide);
    canvas.addEventListener("webglcontextlost", p.onFallback);
    canvas.setAttribute(
      "aria-label",
      "Three-dimensional response map. Drag to rotate and scroll to zoom.",
    );
    this.home();
    this.resize();
  }
  home() {
    this.controls.target.copy(origin);
    this.camera.position.set(5.15, 4.0, 7.65);
    this.camera.zoom = 1;
    this.camera.lookAt(origin);
    this.camera.updateProjectionMatrix();
    this.controls.update();
    this.draw();
  }
  resize = () => {
    this.width = Math.max(1, this.host.clientWidth);
    this.height = Math.max(1, this.host.clientHeight);
    this.renderer.setSize(this.width, this.height);
    const aspect = this.width / this.height;
    const vertical = Math.max(2.07, (this.width < 430 ? 2.36 : 2.08) / aspect);
    if (this.camera instanceof THREE.OrthographicCamera) {
      Object.assign(this.camera, {
        left: -vertical * aspect,
        right: vertical * aspect,
        top: vertical,
        bottom: -vertical,
      });
    } else {
      this.camera.aspect = aspect;
      this.camera.fov = (2 * Math.atan(vertical / 9.25) * 180) / Math.PI;
    }
    this.camera.updateProjectionMatrix();
    this.draw();
  };
  update(p: Props) {
    const was = this.props;
    this.props = p;
    // File previews, search and dialogs update React state without changing the scene.
    // A point move within unchanged geometry only needs a DOM marker update.
    if (
      this.surface &&
      was.boxes === p.boxes &&
      was.opacity === p.opacity &&
      was.reset === p.reset
    ) {
      if (was.plot.q !== p.plot.q) this.placeGuide();
      return;
    }
    if (!this.surface || was.boxes !== p.boxes || was.opacity !== p.opacity) {
      this.clear();
      const m = new THREE.Matrix4();
      const outline: THREE.Vector3[] = [];
      this.shown = p.boxes.filter((box) =>
        dims.every((i) => box.high[i] > box.low[i]),
      );
      const mesh = new THREE.InstancedMesh(
        this.geometry,
        this.material,
        this.shown.length,
      );
      this.material.opacity = p.opacity;
      this.material.transparent = p.opacity < 1;
      this.material.depthWrite = p.opacity >= 1;
      this.material.needsUpdate = true;
      const color = new THREE.Color();
      for (let j = 0; j < this.shown.length; j++) {
        const { low: l, high: h, color: c } = this.shown[j];
        const a = vec(...l),
          b = vec(...h);
        const s = b.clone().sub(a);
        m.makeScale(s.x, s.y, s.z);
        m.setPosition(a.clone().lerp(b, 0.5));
        mesh.setMatrixAt(j, m);
        mesh.setColorAt(j, color.set(c));
        if (outline.length < 80000 && Math.min(s.x, s.y, s.z) > 0.002) {
          for (let d = 0; d < 3; d++)
            for (let u = 0; u < 2; u++)
              for (let v = 0; v < 2; v++) {
                const start = a.clone();
                const i = (d + 1) % 3,
                  k = (d + 2) % 3;
                if (u) start.setComponent(i, b.getComponent(i));
                if (v) start.setComponent(k, b.getComponent(k));
                outline.push(
                  start,
                  start.clone().setComponent(d, b.getComponent(d)),
                );
              }
        }
      }
      this.scene.add(mesh);
      this.surface = mesh;
      this.lines = new THREE.LineSegments(
        new THREE.BufferGeometry().setFromPoints(outline),
        this.outline,
      );
      this.scene.add(this.lines);
    }
    if (was.reset !== p.reset) this.home();
    else this.draw();
  }
  project(v: THREE.Vector3) {
    const c = v.project(this.camera);
    return [((1 + c.x) * this.width) / 2, ((1 - c.y) * this.height) / 2];
  }
  placeGuide() {
    const p = this.props.plot;
    const point = p.q.map((x, i) =>
      ratio(p.map.axes[i], x, p.ordinal),
    ) as Point;
    const [px, py] = this.project(vec(...point));
    this.guide.style.transform = `translate(${px}px,${py}px)`;
  }
  draw = () => {
    if (!this.width || !this.height) return;
    this.renderer.render(this.scene, this.camera);
    this.placeGuide();
    const p = this.props.plot;
    const cam = this.camera.position.clone().sub(this.controls.target);
    const center = this.project(new THREE.Vector3());
    const labels: HTMLSpanElement[] = [];
    for (const d of dims) {
      const base: Point = [
        cam.x > 0 ? 1 : 0,
        cam.z > 0 ? 1 : 0,
        cam.y > 0 ? 0 : 1,
      ];
      // Place the vertical axis on an outer edge.
      if (d === 2) base[0] = 1 - base[0];
      base[d] = 0;
      const a = this.project(vec(...base));
      base[d] = 1;
      const b = this.project(vec(...base));
      const x = b[0] - a[0],
        y = b[1] - a[1],
        r = Math.hypot(x, y);
      if (r < 45) continue;
      const sign =
        x * (a[1] - center[1]) - y * (a[0] - center[0]) >= 0 ? 1 : -1;
      const nx = (-sign * y) / r,
        ny = (sign * x) / r;
      const axis = p.map.axes[d];
      const append = (z: number, dist: number, text: string, title = false) => {
        const el = document.createElement("span");
        el.textContent = text;
        el.className = title ? "axis-title" : "axis-value";
        const tx = a[0] + x * z + nx * dist,
          ty = a[1] + y * z + ny * dist;
        const rot = title ? (Math.atan2(y, x) * 180) / Math.PI : 0;
        el.style.left = tx + "px";
        el.style.top = ty + "px";
        el.style.transform = `translate(-50%,-50%) rotate(${Math.abs(rot) > 90 ? rot + 180 : rot}deg)`;
        labels.push(el);
      };
      const small = this.width < 500 || this.height < 410;
      const ticks = small || r < 150 ? [0.1, 0.9] : [0.1, 0.5, 0.9];
      for (const z of ticks) {
        const index = indexAt(axis, z, p.ordinal);
        const label = tick(axis, index);
        if (small || d !== 2 || z !== 0.5)
          append(
            z,
            (small ? 17 : 20) +
              (d === 2 ? Math.max(0, label.length - 4) * 3 : 0),
            label,
          );
      }
      append(0.5, small ? 29 : 42, names[d], true);
    }
    this.markers.replaceChildren(...labels);
  };
  down = (e: PointerEvent) => {
    this.start = [e.clientX, e.clientY];
    this.hide();
  };
  up = (e: PointerEvent) => {
    if (
      e.button === 0 &&
      Math.hypot(e.clientX - this.start[0], e.clientY - this.start[1]) < 4
    )
      this.pick(e, true);
  };
  move = (e: PointerEvent) => {
    if (!e.buttons && this.shown.length < 50000) this.pick(e, false);
  };
  hide = () => {
    this.tip.hidden = true;
  };
  pick(e: PointerEvent, commit: boolean) {
    if (!this.surface) return;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const x = e.clientX - rect.left,
      y = e.clientY - rect.top;
    this.ray.setFromCamera(
      new THREE.Vector2((x / rect.width) * 2 - 1, 1 - (2 * y) / rect.height),
      this.camera,
    );
    const hit = this.ray.intersectObject(this.surface, false)[0];
    if (hit?.instanceId === undefined) {
      this.hide();
      return;
    }
    const box = this.shown[hit.instanceId],
      v = hit.point;
    const pos = [v.x, v.z, v.y].map((c, i) =>
      Math.min(box.high[i], Math.max(box.low[i], c / size[i] + 0.5)),
    );
    const p = this.props.plot;
    const q = locate(
      box,
      dims.map((i) => indexAt(p.map.axes[i], pos[i], p.ordinal)) as Point,
      p.map,
    );
    if (commit) {
      this.props.onSelect(q);
      this.hide();
      return;
    }
    this.tip.textContent = pointTip(p, q);
    this.tip.hidden = false;
    this.tip.style.left =
      Math.max(8, Math.min(x + 14, this.width - this.tip.offsetWidth - 8)) +
      "px";
    this.tip.style.top = Math.max(8, y - this.tip.offsetHeight - 8) + "px";
  }
  clear() {
    if (this.surface) {
      this.scene.remove(this.surface);
      this.surface.dispose();
    }
    if (this.lines) {
      this.scene.remove(this.lines);
      this.lines.geometry.dispose();
    }
  }
  destroy() {
    this.observer.disconnect();
    this.controls.dispose();
    this.clear();
    this.material.dispose();
    this.geometry.dispose();
    this.outline.dispose();
    this.grid.geometry.dispose();
    this.gridMaterial.dispose();
    this.renderer.domElement.removeEventListener(
      "webglcontextlost",
      this.props.onFallback,
    );
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    this.host.replaceChildren();
  }
}

export function Volume(p: Props) {
  const element = useRef<HTMLDivElement>(null);
  const stage = useRef<Stage | null>(null);
  useEffect(() => {
    try {
      stage.current = new Stage(element.current!, p);
    } catch {
      p.onFallback();
    }
    return () => {
      stage.current?.destroy();
      stage.current = null;
    };
  }, [p.perspective]);
  useEffect(() => {
    stage.current?.update(p);
  }, [p]);
  return <div ref={element} className="volume" data-testid="volume" />;
}
