// Video job page: poll the server for progress and reload when the result is ready.
(() => {
  const box = document.getElementById("job");
  if (!box) return;
  const id = box.dataset.capture;
  const bar = box.querySelector(".progress");
  const fill = bar.querySelector("div");
  const text = document.getElementById("job-text");
  const title = document.getElementById("job-title");

  async function poll() {
    try {
      const r = await fetch(`/api/captures/${id}`, { cache: "no-store" });
      if (!r.ok) throw new Error(r.status);
      const j = await r.json();
      if (j.status === "done" || j.status === "failed") { window.location.reload(); return; }
      const pct = Math.round((j.progress || 0) * 100);
      fill.style.width = pct + "%";
      bar.setAttribute("aria-valuenow", pct);
      title.textContent = j.status === "queued" ? "Waiting to start" : "Checking the video";
      text.textContent = `${pct}% done. This page refreshes by itself when the video is ready.`;
    } catch (e) {
      text.textContent = "Lost contact with the server. Is it still running? Retrying…";
    }
    setTimeout(poll, 2000);
  }
  setTimeout(poll, 1500);
})();
