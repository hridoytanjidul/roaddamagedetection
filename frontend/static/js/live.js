// Live camera: the browser grabs frames, the server detects + tracks, the browser draws the boxes.
// One frame is in flight at a time, so a slow computer lowers the frame rate instead of queueing.
(() => {
  const $ = (id) => document.getElementById(id);
  const video = $("cam"), overlay = $("overlay"), stage = $("stage"), idle = $("idle");
  const startBtn = $("start"), stopBtn = $("stop"), statusEl = $("status"), useGps = $("use-gps");
  const logEl = $("log"), linkEl = $("session-link"), confEl = $("conf");
  const COLORS = window.CLASS_COLORS || {};
  const MAX_SIDE = 960;                      // frames are scaled down before upload; the model sees 640 px anyway
  const grab = document.createElement("canvas");
  let stream = null, running = false, captureId = null, watchId = null, lastPos = null, lastPosAt = 0;
  let frames = 0, t0 = 0, gpsNote = "";

  function setStatus(msg) { statusEl.textContent = msg; }

  function explainCameraError(err) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia)
      return "This page can't use the camera: browsers only allow it on http://127.0.0.1 or on an https:// address.";
    if (err && err.name === "NotAllowedError") return "Camera access was refused. Allow it in the browser's site settings, then start again.";
    if (err && err.name === "NotFoundError") return "No camera was found on this device.";
    if (err && err.name === "NotReadableError") return "The camera is in use by another app. Close it and start again.";
    return "The camera could not be started: " + (err && err.message ? err.message : err);
  }

  function startGps() {
    lastPos = null;
    if (!useGps.checked) { gpsNote = "GPS off: detections are saved without a location."; return; }
    if (!("geolocation" in navigator)) { gpsNote = "This browser has no GPS access: detections are saved without a location."; return; }
    gpsNote = "Waiting for a GPS fix…";
    watchId = navigator.geolocation.watchPosition(
      (p) => { lastPos = p; lastPosAt = Date.now(); gpsNote = `GPS on, ±${Math.round(p.coords.accuracy)} m.`; },
      (e) => { lastPos = null; gpsNote = e.code === 1 ? "Location access was refused: detections are saved without a location."
                                                       : "No GPS fix yet: detections are saved without a location until one arrives."; },
      { enableHighAccuracy: true, maximumAge: 5000, timeout: 20000 });
  }

  function freshPos() {
    // Use the last fix only if it arrived in the last 30 s. A moving phone sends fixes every
    // second or so; a stale fix (lost signal) must not tag new damage with an old position.
    return lastPos && (Date.now() - lastPosAt) < 30000 ? lastPos.coords : null;
  }

  async function start() {
    startBtn.disabled = true;
    linkEl.hidden = true;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    } catch (err) {
      setStatus(explainCameraError(err));
      startBtn.disabled = false;
      return;
    }
    video.srcObject = stream;
    await video.play();
    idle.hidden = true;
    const body = new FormData();
    body.append("conf", confEl.value);
    const r = await fetch("/api/live/start", { method: "POST", body });
    if (!r.ok) { setStatus("The server could not start a session (" + r.status + ")."); stopCamera(); return; }
    captureId = (await r.json()).capture_id;
    document.querySelectorAll("#counts b[data-code]").forEach((b) => { b.textContent = "0"; });
    logEl.innerHTML = '<li class="muted">Nothing yet.</li>';
    startGps();
    running = true; frames = 0; t0 = performance.now();
    stopBtn.disabled = false;
    loop();
  }

  async function loop() {
    if (!running) return;
    const vw = video.videoWidth, vh = video.videoHeight;
    if (!vw) { setTimeout(loop, 50); return; }
    const s = Math.min(1, MAX_SIDE / Math.max(vw, vh));
    grab.width = Math.round(vw * s); grab.height = Math.round(vh * s);
    grab.getContext("2d").drawImage(video, 0, 0, grab.width, grab.height);
    const blob = await new Promise((res) => grab.toBlob(res, "image/jpeg", 0.82));
    const body = new FormData();
    body.append("capture_id", captureId);
    body.append("frame", blob, "frame.jpg");
    const pos = useGps.checked ? freshPos() : null;
    if (pos) { body.append("lat", pos.latitude); body.append("lon", pos.longitude); body.append("accuracy", pos.accuracy); }
    try {
      const r = await fetch("/api/live/frame", { method: "POST", body });
      if (r.status === 409) { setStatus("This session was ended on the server. Start the camera again."); stopCamera(); return; }
      if (!r.ok) throw new Error("server answered " + r.status);
      const j = await r.json();
      if (!running) return;
      draw(j);
      update(j);
      frames++;
      const fps = frames / ((performance.now() - t0) / 1000);
      setStatus(`Running at ${fps.toFixed(1)} frames per second. ${gpsNote}`);
    } catch (err) {
      setStatus("Lost contact with the server (" + err.message + "). Retrying…");
      await new Promise((res) => setTimeout(res, 1000));
    }
    setTimeout(loop, 0);           // next frame as soon as this one is answered
  }

  function draw(j) {
    const dpr = window.devicePixelRatio || 1;
    const W = stage.clientWidth, H = stage.clientHeight;
    overlay.width = W * dpr; overlay.height = H * dpr;
    const ctx = overlay.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    // where the video picture sits inside the stage (object-fit: contain)
    const k = Math.min(W / j.width, H / j.height);
    const ox = (W - j.width * k) / 2, oy = (H - j.height * k) / 2;
    ctx.font = "600 13px Overpass, Helvetica, Arial, sans-serif";
    ctx.textBaseline = "top";
    for (const d of j.detections) {
      const c = COLORS[d.class_code] || "#ffffff";
      const x = ox + d.x1 * k, y = oy + d.y1 * k, w = (d.x2 - d.x1) * k, h = (d.y2 - d.y1) * k;
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = c;
      ctx.setLineDash(d.confirmed ? [] : [6, 4]);    // dashed until the track is confirmed
      ctx.strokeRect(x, y, w, h);
      ctx.setLineDash([]);
      const label = `${d.class_code} ${d.confidence.toFixed(2)}`;
      const tw = ctx.measureText(label).width + 10;
      const ly = y - 20 >= 0 ? y - 20 : y;
      ctx.fillStyle = c;
      ctx.fillRect(x - 1.25, ly, tw, 20);
      ctx.fillStyle = d.class_code === "D40" ? "#1e2227" : "#ffffff";
      ctx.fillText(label, x + 4, ly + 4);
    }
  }

  function update(j) {
    for (const [code, n] of Object.entries(j.counts)) {
      const el = document.querySelector(`#counts b[data-code="${code}"]`);
      if (el) el.textContent = n;
    }
    if (j.new && j.new.length) {
      if (logEl.querySelector(".muted")) logEl.innerHTML = "";
      const time = new Date().toLocaleTimeString();
      for (const n of j.new) {
        const li = document.createElement("li");
        li.innerHTML = `<span class="cls c-${n.class_code}"><span class="sw" aria-hidden="true"></span><b>${n.class_code}</b></span>`
          + ` ${n.confidence.toFixed(2)}, ${time}, ${n.located ? "with location" : "no location"}`;
        logEl.prepend(li);
      }
    }
  }

  function stopCamera() {
    running = false;
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
    if (watchId !== null) navigator.geolocation.clearWatch(watchId);
    watchId = null;
    video.srcObject = null;
    overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
    idle.hidden = false;
    startBtn.disabled = false;
    stopBtn.disabled = true;
  }

  async function stop() {
    const id = captureId;
    stopCamera();
    captureId = null;
    if (!id) return;
    const body = new FormData();
    body.append("capture_id", id);
    await fetch("/api/live/stop", { method: "POST", body });
    setStatus("Stopped. The session was saved.");
    linkEl.innerHTML = `<a href="/captures/${id}">Open this session</a> or see it on the <a href="/map">map</a>.`;
    linkEl.hidden = false;
  }

  startBtn.addEventListener("click", start);
  stopBtn.addEventListener("click", stop);
  window.addEventListener("pagehide", () => {
    if (!captureId) return;
    const body = new FormData();
    body.append("capture_id", captureId);
    navigator.sendBeacon("/api/live/stop", body);
  });
})();
