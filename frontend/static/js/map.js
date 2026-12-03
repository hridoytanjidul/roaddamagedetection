// Damage map: fetch located detections with the current filters and draw dots or a heatmap.
(() => {
  const COLORS = window.CLASS_COLORS || {};
  const form = document.getElementById("filters");
  const countEl = document.getElementById("map-count");
  const emptyEl = document.getElementById("map-empty");

  // No location is assumed: with no data the map shows the whole world.
  const map = L.map("map", { worldCopyJump: true }).setView([20, 0], 2);
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19, attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
  }).addTo(map);

  const dots = L.layerGroup().addTo(map);
  let heat = null, firstLoad = true;

  function query() {
    const p = new URLSearchParams();
    p.append("filtered", "1");
    form.querySelectorAll("input[name=classes]:checked").forEach((c) => p.append("classes", c.value));
    for (const name of ["min_conf", "kind", "date_from", "date_to", "merge_m"]) {
      const v = form.elements[name].value;
      if (v && !((name === "min_conf" || name === "merge_m") && Number(v) === 0)) p.append(name, v);
    }
    return p.toString();
  }

  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  function popup(p) {
    const src = { exif: "photo GPS", browser: "device GPS", gpx: "GPS track", manual: "typed in" }[p.gps_source] || p.gps_source;
    const acc = p.gps_accuracy_m ? `, ±${Math.round(p.gps_accuracy_m)} m` : "";
    const seen = p.count > 1 ? `Seen ${p.count} times (combined), best confidence ${Number(p.confidence).toFixed(2)}<br>`
                             : `Confidence ${Number(p.confidence).toFixed(2)}<br>`;
    return `<b>${esc(p.class_code)}</b> ${esc(p.class_name)}<br>` + seen
      + `${esc(p.detected_at.replace("T", " "))}<br>`
      + `Location: ${esc(src)}${acc}<br>`
      + `<a href="/captures/${p.capture_id}">${esc(p.file || "Open capture")}</a>`;
  }

  async function load() {
    let data;
    try {
      const r = await fetch("/api/detections.geojson?" + query(), { cache: "no-store" });
      data = await r.json();
    } catch (e) {
      countEl.textContent = "Could not load detections from the server.";
      return;
    }
    dots.clearLayers();
    if (heat) { map.removeLayer(heat); heat = null; }
    const feats = data.features;
    const view = form.querySelector("input[name=view]:checked").value;
    const pts = [];
    for (const f of feats) {
      const [lon, lat] = f.geometry.coordinates;
      pts.push([lat, lon, Math.max(0.2, f.properties.confidence) * (f.properties.count || 1)]);
      if (view === "points") {
        L.circleMarker([lat, lon], {
          radius: f.properties.count > 1 ? 7 + Math.min(6, 2 * Math.log2(f.properties.count)) : 7, color: "#ffffff", weight: 2, fillColor: COLORS[f.properties.class_code] || "#555", fillOpacity: 0.95,
        }).bindPopup(popup(f.properties)).addTo(dots);
      }
    }
    if (view === "heat" && pts.length) {
      heat = L.heatLayer(pts, { radius: 22, blur: 18, maxZoom: 17,
        gradient: { 0.2: "#e6d4f2", 0.5: "#b07cd8", 0.8: "#7d3fae", 1.0: "#4a1570" } }).addTo(map);
    }
    const missing = data.matched - data.located;
    const sites = data.merge_m > 0 ? ` Combined into ${data.sites} damaged ${data.sites === 1 ? "spot" : "spots"} (within ${data.merge_m} m).` : "";
    countEl.textContent = `${data.located} ${data.located === 1 ? "detection" : "detections"} on the map.` + sites
      + (missing ? ` ${missing} more match the filters but have no GPS location, so they can't be shown (see Reports).` : "");
    if (!feats.length) {
      emptyEl.innerHTML = data.matched
        ? "None of the matching detections has a location. Photos need GPS tags, or use the live camera with location allowed."
        : 'No detections with a location yet. <a href="/image">Check a geotagged photo</a> or use the <a href="/live">live camera</a> with location allowed.';
      emptyEl.hidden = false;
    } else {
      emptyEl.hidden = true;
      if (firstLoad) {
        map.fitBounds(L.latLngBounds(pts.map((p) => [p[0], p[1]])).pad(0.2), { maxZoom: 17 });
      }
    }
    firstLoad = false;
  }

  form.addEventListener("change", load);
  form.addEventListener("submit", (e) => { e.preventDefault(); load(); });
  load();
})();
