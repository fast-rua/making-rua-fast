// Press and hold to confirm: OFF stops the driver, so neither a click nor PARK's double click may send it (OFF sat
// next to PARK and was pressed by mistake on the cell, 2026-12-04). The button fills while it is held (--hold, 0 to
// 1); releasing it, leaving it or Escape before HOLD_MS cancels. A classic script, loaded before app.js; nothing else
// on the page depends on it (tests/test_operator.py runs it in Node with a stand-in button).
"use strict";

const HOLD_MS = 2000;

function holdToConfirm(button, onConfirm, opts = {}) {
  const ms = opts.ms || HOLD_MS, clock = opts.clock || { now: () => Date.now(), setTimeout, clearTimeout };
  const tickMs = opts.tickMs || 50, onHint = opts.onHint || (() => {});
  let t0 = null, timer = null;
  const set = (f) => button.style.setProperty("--hold", String(f));
  const stop = () => {
    if (timer !== null) clock.clearTimeout(timer);
    timer = null; t0 = null; button.classList.remove("holding"); set(0);
  };
  const step = () => {
    const f = Math.min(1, (clock.now() - t0) / ms);
    set(f);
    if (f >= 1) { stop(); onConfirm(); return; }
    timer = clock.setTimeout(step, tickMs);
  };
  button.addEventListener("pointerdown", (e) => {
    if (e.button !== undefined && e.button !== 0) return;
    if (e.preventDefault) e.preventDefault();
    stop();
    t0 = clock.now(); button.classList.add("holding");
    timer = clock.setTimeout(step, tickMs);
  });
  const early = () => {
    if (t0 === null) return;
    const held = clock.now() - t0;
    stop();
    if (held < ms) onHint(`hold ${(ms / 1000).toFixed(0)} s to confirm (released after ${(held / 1000).toFixed(1)} s)`);
  };
  for (const ev of ["pointerup", "pointerleave", "pointercancel"]) button.addEventListener(ev, early);
  button.addEventListener("keydown", (e) => { if (e.key === "Escape") stop(); });
  button.addEventListener("click", (e) => { if (e.preventDefault) e.preventDefault(); });   // a click alone: nothing
  return { cancel: stop };
}

if (typeof module !== "undefined") module.exports = { holdToConfirm, HOLD_MS };
