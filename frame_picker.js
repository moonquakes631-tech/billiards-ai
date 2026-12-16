export default function ({ parentElement, data, setTriggerValue }) {
  const canvas = parentElement.querySelector("canvas");
  const centerButton = parentElement.querySelector("[data-center]");
  const resetButton = parentElement.querySelector("[data-reset]");
  const zoomIn = parentElement.querySelector("[data-zoom-in]");
  const zoomOut = parentElement.querySelector("[data-zoom-out]");
  const undoButton = parentElement.querySelector("[data-undo]");
  const confirmButton = parentElement.querySelector("[data-confirm]");
  const hint = parentElement.querySelector("[data-hint]");
  const context = canvas.getContext("2d");
  const image = new Image();
  const listeners = new AbortController();
  const stateKey = Symbol.for("cueAnalysis.framePicker");
  if (globalThis[stateKey]?.viewer !== data.viewer) {
    globalThis[stateKey] = { viewer: data.viewer, frame: -1, zoom: 1, x: .5, y: .5, pending: [] };
  }
  const state = globalThis[stateKey];
  state.listeners?.abort();
  state.listeners = listeners;
  state.saving = false;

  if (state.frame !== data.frame || state.revision !== data.revision) {
    state.pending = [];
    state.tooClose = false;
    state.frame = data.frame;
    state.revision = data.revision;
  }

  const view = () => ({ size: 1 / state.zoom, left: state.x - 0.5 / state.zoom,
                        top: state.y - 0.5 / state.zoom });
  const toCanvas = ([x, y], area) => [
    (x / data.width - area.left) / area.size * canvas.width,
    (y / data.height - area.top) / area.size * canvas.height
  ];

  function paint() {
    hint.textContent = data.pickPlayer ? "请点目标球员的脸部中央。关闭「选球员模式」后可继续标杆身。"
      : state.tooClose ? "第二点太近。已保留第 1 点，请沿杆身往远处点。"
      : state.pending.length === 1 ? "已选第 1 点。请沿同一段杆身点第 2 点。"
      : state.saving ? "正在保存杆身标记…"
      : state.pending.length === 2 ? "已选 2 点。确认绿线沿着杆身，再点「确认杆身」。"
      : data.points.length === 2 ? "杆身已标记。想重标时，重新点两个位置。"
      : "请点击木色杆身中线上的第 1 点。";
    undoButton.disabled = data.pickPlayer || state.saving || !state.pending.length;
    canvas.classList.toggle("is-zoomed", state.zoom > 1);
    zoomIn.disabled = state.zoom >= 8;
    zoomOut.disabled = state.zoom <= 1;
    confirmButton.disabled = data.pickPlayer || state.saving || state.pending.length !== 2;
    const area = view();
    if (!image.complete || !image.naturalWidth) return;
    context.drawImage(image, area.left * image.width, area.top * image.height,
                      area.size * image.width, area.size * image.height,
                      0, 0, canvas.width, canvas.height);
    const points = state.pending.length ? state.pending : data.points;
    const marks = points.map(point => toCanvas(point, area));
    if (marks.length === 2) {
      context.strokeStyle = "#61f5bf";
      context.lineWidth = 2;
      context.beginPath();
      context.moveTo(...marks[0]);
      context.lineTo(...marks[1]);
      context.stroke();
    }
    const scale = canvas.height / Math.max(1, canvas.getBoundingClientRect().height);
    if (data.player) {
      const [x, y] = toCanvas(data.player, area);
      context.beginPath();
      context.arc(x, y, 10 * scale, 0, Math.PI * 2);
      context.strokeStyle = "#ed9bff";
      context.lineWidth = 3 * scale;
      context.stroke();
    }
    for (const [index, [x, y]] of marks.entries()) {
      context.beginPath();
      context.arc(x, y, 8 * scale, 0, Math.PI * 2);
      context.fillStyle = "#61f5bf";
      context.strokeStyle = "#0d2c24";
      context.lineWidth = 2;
      context.fill();
      context.stroke();
      context.fillStyle = "#0d2c24";
      context.font = "bold " + 10 * scale + "px sans-serif";
      context.textAlign = "center";
      context.textBaseline = "middle";
      context.fillText(String(index + 1), x, y);
    }
  }

  function setView(zoom, x, y) {
    state.zoom = Math.max(1, Math.min(8, zoom));
    const margin = 0.5 / state.zoom;
    state.x = Math.max(margin, Math.min(1 - margin, x));
    state.y = Math.max(margin, Math.min(1 - margin, y));
    paint();
  }

  function sourcePosition(event) {
    const bounds = canvas.getBoundingClientRect();
    const area = view();
    return [area.left + area.size * (event.clientX - bounds.left) / bounds.width,
            area.top + area.size * (event.clientY - bounds.top) / bounds.height];
  }

  canvas.addEventListener("wheel", event => {
    event.preventDefault();
    const [x, y] = sourcePosition(event);
    const zoom = Math.max(1, Math.min(8, state.zoom * (event.deltaY < 0 ? 1.4 : 1 / 1.4)));
    const distance = state.zoom / zoom;
    setView(zoom, x + (state.x - x) * distance, y + (state.y - y) * distance);
  }, { passive: false, signal: listeners.signal });

  let drag;
  let dragged = false;
  canvas.addEventListener("pointerdown", event => {
    if (!event.isPrimary || event.button !== 0) return;
    dragged = false;
    if (state.zoom <= 1) return;
    const bounds = canvas.getBoundingClientRect();
    drag = { id: event.pointerId, clientX: event.clientX, clientY: event.clientY,
             x: state.x, y: state.y, width: bounds.width, height: bounds.height };
    canvas.setPointerCapture(event.pointerId);
  }, { signal: listeners.signal });
  canvas.addEventListener("pointermove", event => {
    if (drag?.id !== event.pointerId) return;
    const dx = event.clientX - drag.clientX;
    const dy = event.clientY - drag.clientY;
    if (Math.hypot(dx, dy) > 5) dragged = true;
    if (dragged) setView(state.zoom, drag.x - dx / (drag.width * state.zoom),
                         drag.y - dy / (drag.height * state.zoom));
  }, { signal: listeners.signal });
  for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
    canvas.addEventListener(name, event => {
      if (drag?.id === event.pointerId) drag = null;
    }, { signal: listeners.signal });
  }

  canvas.addEventListener("click", event => {
    if (dragged || !image.naturalWidth) return;
    const [x, y] = sourcePosition(event);
    const point = [Math.round(x * (data.width - 1)), Math.round(y * (data.height - 1))];
    if (data.pickPlayer) {
      setTriggerValue("player", { frame: data.frame, point });
      return;
    }
    if (state.pending.length === 2) return;
    if (state.pending.length === 1) {
      const [firstX, firstY] = state.pending[0];
      state.tooClose = Math.hypot(point[0] - firstX, point[1] - firstY) < data.minSpan;
      if (!state.tooClose) state.pending.push(point);
    } else {
      state.pending = [point];
      state.tooClose = false;
    }
    paint();
  }, { signal: listeners.signal });

  centerButton.addEventListener("click", () => {
    const [x, y] = state.pending[0] || data.focus || [data.width / 2, data.height / 2];
    setView(4, x / data.width, y / data.height);
  }, { signal: listeners.signal });
  zoomIn.addEventListener("click", () => setView(state.zoom * 1.5, state.x, state.y),
                          { signal: listeners.signal });
  zoomOut.addEventListener("click", () => setView(state.zoom / 1.5, state.x, state.y),
                           { signal: listeners.signal });
  resetButton.addEventListener("click", () => setView(1, .5, .5),
                              { signal: listeners.signal });

  confirmButton.addEventListener("click", () => {
    if (state.pending.length !== 2 || state.saving) return;
    state.saving = true;
    paint();
    setTriggerValue("segment", { frame: data.frame, points: state.pending.slice() });
  }, { signal: listeners.signal });

  undoButton.addEventListener("click", () => {
    if (state.saving) return;
    state.pending.pop();
    state.tooClose = false;
    paint();
  }, { signal: listeners.signal });

  image.onload = () => {
    canvas.width = image.width;
    canvas.height = image.height;
    paint();
  };
  image.src = "data:image/jpeg;base64," + data.jpeg;
  return () => {
    listeners.abort();
    image.onload = null;
  };
}
