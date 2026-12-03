// Small helpers shared by every page.

// Show the current value next to every range slider.
document.querySelectorAll("output[data-for]").forEach((out) => {
  const input = document.getElementById(out.dataset.for);
  if (!input) return;
  const show = () => { out.textContent = Number(input.value).toFixed(2); };
  input.addEventListener("input", show);
  show();
});

// Upload forms: disable the button and say what is happening while the server works.
document.querySelectorAll("form[data-busy]").forEach((form) => {
  form.addEventListener("submit", () => {
    const btn = form.querySelector("button[type=submit]");
    if (!btn) return;
    btn.setAttribute("aria-busy", "true");
    btn.disabled = true;
    btn.textContent = form.dataset.busy;
  });
});

// Ask before destructive actions.
document.querySelectorAll("form[data-confirm]").forEach((form) => {
  form.addEventListener("submit", (e) => {
    if (!window.confirm(form.dataset.confirm)) e.preventDefault();
  });
});

// Drag and drop onto the dashed upload areas.
document.querySelectorAll(".drop").forEach((zone) => {
  const input = zone.querySelector("input[type=file]");
  if (!input) return;
  ["dragenter", "dragover"].forEach((ev) => zone.addEventListener(ev, (e) => {
    e.preventDefault(); zone.classList.add("dragover");
  }));
  ["dragleave", "drop"].forEach((ev) => zone.addEventListener(ev, () => zone.classList.remove("dragover")));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    if (e.dataTransfer && e.dataTransfer.files.length) {
      input.files = e.dataTransfer.files;
      input.dispatchEvent(new Event("change"));
    }
  });
});
