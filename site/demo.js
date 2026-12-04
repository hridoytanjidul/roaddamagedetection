// Photo demo: resize in the browser, send to /api/detect, draw the boxes on a canvas.
(() => {
  const COLORS = { D00: "#2a78d6", D10: "#eb6834", D20: "#1baf7a", D40: "#eda100" };
  const NAMES = { D00: "longitudinal crack", D10: "transverse crack", D20: "alligator crack", D40: "pothole" };
  const MAX_SIDE = 1280;
  const $ = (id) => document.getElementById(id);
  const statusEl = $("status"), result = $("result"), canvas = $("canvas"), conf = $("conf");
  let current = null;            // {bitmap, blob}

  const say = (msg) => { statusEl.textContent = msg; };

  async function prepare(source) {
    // createImageBitmap applies the photo's EXIF rotation, like the app does
    const bitmap = await createImageBitmap(source, { imageOrientation: "from-image" });
    const s = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
    const c = document.createElement("canvas");
    c.width = Math.round(bitmap.width * s); c.height = Math.round(bitmap.height * s);
    c.getContext("2d").drawImage(bitmap, 0, 0, c.width, c.height);
    const blob = await new Promise((res) => c.toBlob(res, "image/jpeg", 0.9));
    return { bitmap: await createImageBitmap(c), blob };
  }

  async function check() {
    if (!current) return;
    say("Checking the photo…");
    try {
      const r = await fetch(`/api/detect?conf=${conf.value}`, {
        method: "POST", headers: { "Content-Type": "image/jpeg" }, body: current.blob });
      const j = await r.json();
      if (!r.ok) { say(j.error || `The server answered ${r.status}.`); return; }
      draw(j); list(j);
      say(j.detections.length ? "" : "No damage found above this confidence. Try a lower minimum confidence, or a photo taken from a vehicle looking ahead.");
    } catch (e) {
      say("Could not reach the server. Check your internet connection and try again.");
    }
  }

  function draw(j) {
    const { bitmap } = current;
    canvas.width = bitmap.width; canvas.height = bitmap.height;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(bitmap, 0, 0);
    const k = bitmap.width / j.width;                       // server coordinates -> canvas
    const lw = Math.max(2, Math.round(bitmap.width / 320));
    ctx.font = `600 ${Math.max(12, Math.round(bitmap.width / 55))}px Overpass, Helvetica, Arial, sans-serif`;
    ctx.textBaseline = "top";
    for (const d of [...j.detections].reverse()) {
      const [x1, y1, x2, y2] = d.box.map((v) => v * k);
      const c = COLORS[d.class_code];
      ctx.lineWidth = lw; ctx.strokeStyle = c; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const label = `${d.class_code} ${d.confidence.toFixed(2)}`;
      const th = parseInt(ctx.font.match(/(\d+)px/)[1], 10) + 6, tw = ctx.measureText(label).width + 10;
      const ly = y1 - th >= 0 ? y1 - th : y1;
      ctx.fillStyle = c; ctx.fillRect(x1 - lw / 2, ly, tw, th);
      ctx.fillStyle = d.class_code === "D40" ? "#1e2227" : "#fff"; ctx.fillText(label, x1 + 4, ly + 3);
    }
    result.hidden = false;
  }

  function list(j) {
    $("counts").innerHTML = Object.entries(j.counts).map(([code, n]) =>
      `<li><span><span class="sw" style="--c:${COLORS[code]}"></span><b>${code}</b> ${NAMES[code]}</span><b>${n}</b></li>`).join("");
    $("table").querySelector("tbody").innerHTML = j.detections.map((d) =>
      `<tr><th scope="row"><span class="sw" style="--c:${COLORS[d.class_code]}"></span><b>${d.class_code}</b> ${d.class_name}</th><td>${d.confidence.toFixed(2)}</td></tr>`).join("")
      || `<tr><td colspan="2">Nothing above confidence ${j.confidence_threshold}</td></tr>`;
    $("found").textContent = j.detections.length ? `${j.detections.length} found` : "No damage found";
    $("timing").textContent = `Analysed in ${j.milliseconds} ms on the server, photo ${j.width} × ${j.height} px.`;
  }

  async function use(source) {
    say("Preparing the photo…");
    try { current = await prepare(source); }
    catch (e) { say("This file could not be opened as a photo. Use a JPEG or PNG (iPhone HEIC photos: export as JPEG)."); return; }
    check();
  }

  $("file").addEventListener("change", (e) => e.target.files[0] && use(e.target.files[0]));
  const drop = $("drop");
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) use(f); });
  document.querySelectorAll(".sample").forEach((b) => b.addEventListener("click", async () => {
    say("Loading the sample…");
    const r = await fetch(b.dataset.src); use(await r.blob());
  }));
  conf.addEventListener("input", () => { $("confOut").textContent = Number(conf.value).toFixed(2); });
  conf.addEventListener("change", check);
})();
