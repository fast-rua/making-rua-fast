// The Model saw tab: the images the model received in the episode on this driver (robotd/dashboard/observations.py:
// the [views] images attached to bash results, the images in action reports, pushes and looks), newest first, each
// with the call or message it came with; click one to see it whole. A classic script after app.js (its $ and el);
// it only reads api/obs, never the driver.
"use strict";

(function () {
  let obsSeq = -1, obsN = 0;
  const pane = $("obs-list"), box = $("obs-box"), big = $("obs-big"), cap = $("obs-cap");

  const clock = (wall) => wall ? new Date(wall * 1000).toLocaleTimeString([], { hour12: false }) : "—";

  function openBig(img, entry) {
    big.src = `api/obs/img/${img.n}`;
    cap.textContent = `${img.caption || img.label || "image"} · ${clock(entry.wall)} · ${entry.kind}: ${entry.call}`;
    box.classList.remove("hidden");
  }
  box.addEventListener("click", () => box.classList.add("hidden"));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") box.classList.add("hidden"); });

  function render(o) {
    const head = $("obs-count");
    if (!o.runs) {
      head.textContent = "";
      pane.innerHTML = '<div class="dim views-empty">Off: start the dashboard with --runs DIR (the episodes\' run directories).</div>';
      return;
    }
    head.textContent = o.run ? `${o.run} · ${o.state || "?"} · ${o.images} image${o.images === 1 ? "" : "s"}` : "";
    pane.textContent = "";
    if (o.error) pane.append(el("div", "dim views-empty", `could not read the run: ${o.error}`));
    if (!o.run) {
      pane.append(el("div", "dim views-empty", `No episode on this driver (${o.addr}) in ${o.runs} yet.`));
      return;
    }
    if (!o.entries.length) pane.append(el("div", "dim views-empty", "The model has received no image yet."));
    for (const entry of o.entries) {
      const item = el("div", "obs-item");
      const vh = el("div", "vh");
      vh.append(el("b", null, clock(entry.wall)), el("span", "note", entry.kind));
      const call = el("div", "obs-call", entry.call);
      call.title = entry.full || entry.call;
      const row = el("div", "obs-imgs");
      for (const img of entry.images) {
        const fig = el("figure");
        const im = el("img");
        im.loading = "lazy";
        im.src = `api/obs/img/${img.n}?thumb=1`;
        im.alt = img.caption || img.label || "image";
        im.title = img.label || "";
        im.addEventListener("click", () => openBig(img, entry));
        fig.append(im, el("figcaption", null, img.caption || img.label || ""));
        row.append(fig);
      }
      item.append(vh, call, row);
      pane.append(item);
    }
  }

  async function poll() {
    try {
      const r = await fetch("api/obs", { cache: "no-store", signal: timeout(3000) });
      const o = await r.json();
      if (o.seq !== obsSeq) {
        const n = o.images || 0;
        if (obsSeq >= 0 && n > obsN && !$("pane-obs").classList.contains("active")) $("obs-dot").style.background = "var(--accent)";
        obsSeq = o.seq; obsN = n;
        render(o);
      }
    } catch (e) { /* the dashboard server is down: the stop bar says so */ }
  }
  document.querySelector('#tabbar [data-tab="obs"]').addEventListener("click", () => {
    if (window.Joints) Joints.select("obs");
    $("obs-dot").style.background = "";
  });
  poll();
  setInterval(poll, 1500);
})();
