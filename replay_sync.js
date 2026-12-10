export default function ({ parentElement, data }) {
  const status = parentElement.querySelector("[data-playback-time]");
  const signed = (value, digits) => (value > 0 ? "+" : "") + value.toFixed(digits);
  const { fps, slots, times, offsets, firstFrame } = data;
  let unbind = () => {};
  let currentVideo;
  let currentChart;
  let currentSpeedControls;
  let currentReplayControls;

  function bind(video, chart, speedControls, replayControls) {
    const events = new AbortController();
    const initialPosition = chart.style.position;
    const setPosition = getComputedStyle(chart).position === "static";
    if (setPosition) chart.style.position = "relative";

    const cursor = document.createElement("div");
    Object.assign(cursor.style, {
      position: "absolute", inset: "0", zIndex: "2", pointerEvents: "none", overflow: "hidden",
    });
    cursor.setAttribute("aria-hidden", "true");
    const line = document.createElement("div");
    Object.assign(line.style, {
      position: "absolute", width: "2px", background: "#2165bd", transform: "translateX(-50%)",
    });
    const dot = document.createElement("div");
    Object.assign(dot.style, {
      position: "absolute", width: "10px", height: "10px", borderRadius: "50%",
      background: "#2165bd", border: "2px solid white", transform: "translate(-50%, -50%)",
    });
    cursor.append(line, dot);
    chart.append(cursor);

    const resetView = bindReplayZoom(video, replayControls, events.signal);
    const stepButtons = [...replayControls.querySelectorAll("[data-step]")];
    const zoomProgress = replayControls.querySelector("[data-zoom-progress]");
    const zoomPlay = replayControls.querySelector("[data-zoom-play]");
    const contactSlot = slots.findIndex(row => times[row] === 0);
    zoomProgress.max = String(slots.length - 1);
    let currentSlot = 0;
    let currentRow;
    let frameRequest = null;
    const decodedFrames = typeof video.requestVideoFrameCallback === "function";

    function paint() {
      const x = chart._fullLayout?.xaxis;
      const y = chart._fullLayout?.yaxis;
      if (currentRow === undefined || typeof x?.d2p !== "function"
          || typeof y?.d2p !== "function") return;
      const time = times[currentRow];
      const value = offsets[currentRow];
      const left = x.d2p(time);
      const top = Number.isFinite(value) ? y.d2p(value) : NaN;
      cursor.hidden = !Number.isFinite(left) || left < -1 || left > x._length + 1;
      line.style.left = (x._offset + left) + "px";
      line.style.top = y._offset + "px";
      line.style.height = y._length + "px";
      dot.hidden = !Number.isFinite(top) || top < 0 || top > y._length;
      if (!dot.hidden) {
        dot.style.left = line.style.left;
        dot.style.top = (y._offset + top) + "px";
      }
      const detail = Number.isFinite(value) ? signed(value, 2) + " px" : "该帧无有效测量";
      status.textContent = "当前 " + signed(time, 3) + " s · 第 " + (firstFrame + currentRow)
        + " 帧 · " + detail;
    }

    function adjacentSlot(direction) {
      let slot = currentSlot + direction;
      while (slots[slot] === slots[currentSlot]) slot += direction;
      return slot;
    }

    function showSlot(slot) {
      currentSlot = Math.max(0, Math.min(slots.length - 1, slot));
      const mediaReady = Number.isFinite(video.duration);
      zoomProgress.value = String(currentSlot);
      zoomProgress.disabled = !mediaReady;
      for (const button of stepButtons) {
        const key = button.dataset.step;
        button.disabled = !mediaReady || (key === "previous" ? adjacentSlot(-1) < 0
          : key === "next" ? adjacentSlot(1) >= slots.length : contactSlot < 0);
      }
      const row = slots[currentSlot];
      if (currentRow === row) return;
      currentRow = row;
      paint();
    }

    function mediaClock() {
      showSlot(Math.floor(video.currentTime * fps + 1e-6));
    }

    function follow() {
      if (frameRequest !== null) return;
      if (decodedFrames) {
        frameRequest = video.requestVideoFrameCallback((_, metadata) => {
          frameRequest = null;
          if (!video.seeking) showSlot(Math.round(metadata.mediaTime * fps));
          follow();
        });
      } else if (!video.paused && !video.ended) {
        frameRequest = requestAnimationFrame(() => {
          frameRequest = null;
          mediaClock();
          follow();
        });
      }
    }

    function jumpToSlot(slot) {
      if (slot < 0 || slot >= slots.length || !Number.isFinite(video.duration)) return;
      video.pause();
      video.currentTime = Math.min(Math.max(0, video.duration - .001), (slot + .25) / fps);
      showSlot(slot);
    }

    for (const button of stepButtons) {
      button.addEventListener("click", () => {
        const key = button.dataset.step;
        jumpToSlot(key === "contact" ? contactSlot : adjacentSlot(key === "previous" ? -1 : 1));
      }, { signal: events.signal });
    }
    zoomProgress.addEventListener("input", () => jumpToSlot(Number(zoomProgress.value)),
      { signal: events.signal });
    zoomPlay.addEventListener("click", () => {
      if (video.paused) video.play().catch(() => {});
      else video.pause();
    }, { signal: events.signal });
    function reflectPlayback() {
      zoomPlay.textContent = video.paused ? "播放" : "暂停";
    }
    for (const name of ["play", "pause", "ended"]) {
      video.addEventListener(name, reflectPlayback, { signal: events.signal });
    }
    reflectPlayback();

    function seek(time) {
      if (!Number.isFinite(time) || !Number.isFinite(video.duration)) return;
      let lo = 0, hi = slots.length;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (times[slots[mid]] < time) lo = mid + 1;
        else hi = mid;
      }
      const right = Math.min(lo, slots.length - 1);
      const left = Math.max(0, right - 1);
      const slot = Math.abs(times[slots[left]] - time) < Math.abs(times[slots[right]] - time)
        ? left : right;
      jumpToSlot(slot);
    }

    function pointerTime(event) {
      const { xaxis: x, yaxis: y } = chart._fullLayout || {};
      if (typeof x?.p2d !== "function" || !y) return NaN;
      const bounds = chart.getBoundingClientRect();
      const left = event.clientX - bounds.left - x._offset;
      const top = event.clientY - bounds.top - y._offset;
      if (left < 0 || left > x._length || top < 0 || top > y._length) return NaN;
      return x.p2d(left);
    }

    let press;
    function trackDrag(event) {
      if (press?.id === event.pointerId
          && Math.hypot(event.clientX - press.x, event.clientY - press.y) > 5) {
        press.dragged = true;
      }
    }

    chart.addEventListener("pointerdown", event => {
      if (!event.isPrimary || event.button !== 0 || event.target.closest?.(".modebar")
          || !Number.isFinite(pointerTime(event))) return;
      press = { id: event.pointerId, x: event.clientX, y: event.clientY, dragged: false };
    }, { capture: true, signal: events.signal });
    window.addEventListener("pointermove", trackDrag, { capture: true, signal: events.signal });
    window.addEventListener("pointerup", event => {
      if (press?.id !== event.pointerId) return;
      trackDrag(event);
      const wasDrag = press.dragged;
      press = null;
      if (!wasDrag) seek(pointerTime(event));
    }, { capture: true, signal: events.signal });
    window.addEventListener("pointercancel", event => {
      if (press?.id === event.pointerId) press = null;
    }, { capture: true, signal: events.signal });

    for (const button of parentElement.querySelectorAll("[data-zoom]")) {
      button.addEventListener("click", () => {
        const nativeButton = chart.querySelector('.modebar-btn[data-attr="zoom"][data-val="'
          + button.dataset.zoom + '"]');
        nativeButton?.click();
      }, { signal: events.signal });
    }

    const rates = speedControls.querySelectorAll("[data-play-rate]");
    function reflectRate() {
      for (const button of rates) {
        button.setAttribute("aria-pressed", String(Number(button.dataset.playRate) === video.playbackRate));
      }
    }
    for (const button of rates) {
      button.addEventListener("click", () => {
        const rate = Number(button.dataset.playRate);
        video.defaultPlaybackRate = video.playbackRate = rate;
        reflectRate();
      }, { signal: events.signal });
    }
    video.addEventListener("ratechange", reflectRate, { signal: events.signal });
    reflectRate();

    for (const name of ["loadedmetadata", "seeked", "seeking", "ended"]) {
      video.addEventListener(name, mediaClock, { signal: events.signal });
    }
    if (!decodedFrames) {
      video.addEventListener("timeupdate", mediaClock, { signal: events.signal });
    }
    video.addEventListener("play", follow, { signal: events.signal });
    chart.on("plotly_afterplot", paint);
    chart.on("plotly_relayout", paint);
    const resize = new ResizeObserver(paint);
    resize.observe(chart);
    mediaClock();
    follow();

    return () => {
      events.abort();
      resetView();
      if (frameRequest !== null) {
        if (decodedFrames) video.cancelVideoFrameCallback(frameRequest);
        else cancelAnimationFrame(frameRequest);
      }
      chart.removeListener?.("plotly_afterplot", paint);
      chart.removeListener?.("plotly_relayout", paint);
      resize.disconnect();
      cursor.remove();
      if (setPosition) chart.style.position = initialPosition;
    };
  }

  function attach() {
    const video = document.querySelector(".st-key-cue-replay-media video");
    const chart = document.querySelector(".st-key-cue-replay-plot .js-plotly-plot");
    const speedControls = document.querySelector(".st-key-cue-replay-media .cue-speed");
    const replayControls = document.querySelector(".st-key-cue-replay-media .cue-replay-controls");
    if (video === currentVideo && chart === currentChart && speedControls === currentSpeedControls
        && replayControls === currentReplayControls) return;
    if (!video || !speedControls || !replayControls || !chart?._fullLayout?.xaxis
        || typeof chart.on !== "function") return;
    unbind();
    currentVideo = video;
    currentChart = chart;
    currentSpeedControls = speedControls;
    currentReplayControls = replayControls;
    unbind = bind(video, chart, speedControls, replayControls);
  }

  const observer = new MutationObserver(attach);
  observer.observe(document.body, { childList: true, subtree: true });
  attach();
  return () => {
    observer.disconnect();
    unbind();
  };
}
