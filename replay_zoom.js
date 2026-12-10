export function bindReplayZoom(video, controls, signal) {
  const viewport = video.parentElement;
  const playback = controls.querySelector("[data-zoom-playback]");
  const level = controls.querySelector("[data-zoom-level]");
  const buttons = [...controls.querySelectorAll("[data-view]")];
  const original = {
    controls: video.controls,
    transform: video.style.transform,
    origin: video.style.transformOrigin,
    overflow: viewport.style.overflow,
  };
  let zoom = 1;
  let centerX = .5;
  let centerY = .5;
  let drag;

  function setView(value, x, y) {
    zoom = Math.max(1, Math.min(10, value));
    const margin = .5 / zoom;
    centerX = Math.max(margin, Math.min(1 - margin, x));
    centerY = Math.max(margin, Math.min(1 - margin, y));
    const enlarged = zoom > 1;
    const left = (centerX - margin) * zoom * 100;
    const top = (centerY - margin) * zoom * 100;
    video.style.transformOrigin = enlarged ? "0 0" : original.origin;
    video.style.transform = enlarged
      ? "translate(" + (-left) + "%, " + (-top) + "%) scale(" + zoom + ")" : original.transform;
    video.controls = !enlarged && original.controls;
    viewport.style.overflow = enlarged ? "hidden" : original.overflow;
    viewport.classList.toggle("cue-replay-panning", enlarged);
    playback.hidden = !enlarged;
    level.textContent = (Math.round(zoom * 10) / 10) + "×";
    for (const button of buttons) {
      button.disabled = button.dataset.view === "in" ? zoom >= 10 : !enlarged;
    }
  }

  viewport.addEventListener("wheel", event => {
    const box = viewport.getBoundingClientRect();
    if (!box.width || !box.height) return;
    const next = Math.max(1, Math.min(10, zoom * (event.deltaY < 0 ? 1.25 : .8)));
    // At original size, scrolling down still scrolls the page.
    if (next === zoom) return;
    event.preventDefault();
    const x = (event.clientX - box.left) / box.width - .5;
    const y = (event.clientY - box.top) / box.height - .5;
    const scale = 1 / zoom - 1 / next;
    setView(next, centerX + x * scale, centerY + y * scale);
  }, { passive: false, signal });

  viewport.addEventListener("pointerdown", event => {
    if (zoom <= 1 || !event.isPrimary || event.button !== 0) return;
    const box = viewport.getBoundingClientRect();
    if (!box.width || !box.height) return;
    event.preventDefault();
    viewport.setPointerCapture(event.pointerId);
    drag = { id: event.pointerId, x: event.clientX, y: event.clientY,
             centerX, centerY, width: box.width, height: box.height };
  }, { signal });
  viewport.addEventListener("pointermove", event => {
    if (drag?.id !== event.pointerId) return;
    setView(zoom, drag.centerX - (event.clientX - drag.x) / (drag.width * zoom),
            drag.centerY - (event.clientY - drag.y) / (drag.height * zoom));
  }, { signal });
  for (const name of ["lostpointercapture", "pointerup", "pointercancel"]) {
    viewport.addEventListener(name, event => {
      if (drag?.id === event.pointerId) drag = null;
    }, { signal });
  }
  for (const button of buttons) {
    button.addEventListener("click", () => {
      if (button.dataset.view === "reset") setView(1, .5, .5);
      else setView(zoom * (button.dataset.view === "in" ? 1.5 : 1 / 1.5), centerX, centerY);
    }, { signal });
  }

  return () => setView(1, .5, .5);
}
