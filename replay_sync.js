export default function ({ parentElement, data }) {
  const status = parentElement.querySelector("[data-playback-time]");
  const signed = (value, digits) => (value > 0 ? "+" : "") + value.toFixed(digits);
  const { fps, slots, times, series, firstFrame } = data;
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
    const panels = series.map(item => {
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
      return { ...item, line, dot };
    });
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
      if (currentRow === undefined) return;
      const time = times[currentRow];
      const details = [];
      for (const { label, axis, verticalAxis, values, line, dot } of panels) {
        const x = chart._fullLayout?.[axis];
        const y = chart._fullLayout?.[verticalAxis];
        const value = values[currentRow];
        const left = x?.d2p?.(time);
        const top = Number.isFinite(value) ? y?.d2p?.(value) : NaN;
        line.hidden = !Number.isFinite(left) || !y || left < -1 || left > x._length + 1;
        dot.hidden = line.hidden || !Number.isFinite(top) || top < 0 || top > y._length;
        if (!line.hidden) {
          line.style.left = (x._offset + left) + "px";
          line.style.top = y._offset + "px";
          line.style.height = y._length + "px";
        }
        if (!dot.hidden) {
          dot.style.left = line.style.left;
          dot.style.top = (y._offset + top) + "px";
        }
        const detail = Number.isFinite(value)
          ? (axis === "xaxis" ? signed(value, 2) : value.toFixed(2)) + " px" : "无有效测量";
        details.push(label + " " + detail);
      }
      status.textContent = "当前 " + signed(time, 3) + " s · 第 " + (firstFrame + currentRow)
        + " 帧 · " + details.join(" · ");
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
      const bounds = chart.getBoundingClientRect();
      for (const { axis, verticalAxis } of panels) {
        const x = chart._fullLayout?.[axis];
        const y = chart._fullLayout?.[verticalAxis];
        if (typeof x?.p2d !== "function" || !y) continue;
        const left = event.clientX - bounds.left - x._offset;
        const top = event.clientY - bounds.top - y._offset;
        if (left >= 0 && left <= x._length && top >= 0 && top <= y._length) return x.p2d(left);
      }
      return NaN;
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
