// js_on_load for the workspace gr.HTML (gradio_app/page.py). Runs once; listeners sit on `element`, which survives
// every re-render, and UI-only state (open panel, tab, lines, focus) is re-applied after each one.
const tab = () => (location.hash === "#cara" ? "cara" : "ukur");
const ui = { view: tab(), drawer: null, pop: null, opener: null, lines: true, big: false, hole: null, busy: false, scene: "photo", look: "photo" };
const $ = (sel) => element.querySelector(sel);

function send(type, extra) {
  ui.big = type === "sample" || type === "reset" || type === "upload";
  // A new photo starts clean; Gradio keeps the typed location otherwise, and it would go into the wrong report.
  if (ui.big) { ui.drawer = null; ui.pop = null; ui.hole = null; ui.scene = "photo"; $("#loc").value = ""; held = null; }
  queue.push(Object.assign({ type, seq: ++seq }, extra || {}));
  pump();
}
// One action at a time, the next once the page shows the last one's answer (data-seq). Sent
// together, Gradio's client sometimes dropped an answer: the server had counted a hole that the
// page still showed as out.
const UPLOAD_MS = 120000;
let seq = 0, flying = null, timer = null, uploadId = 0, staleBefore = 0, lastSeq = 0, lastHtml = props.value;
const queue = [];
const serverErr = () => ($(".ws-root") && $(".ws-root").dataset.serverErr) || "";
function failUpload(why = serverErr()) {
  if (!ui.busy && !(flying && flying.type === "upload")) return;
  uploadId++;
  clearTimeout(timer); timer = null;
  if (flying && flying.type === "upload") { staleBefore = Math.max(staleBefore, flying.seq); flying = null; }
  ui.busy = false;
  const title = $(".drop-title"), err = $(".drop-err");
  if (title) title.textContent = "Seret foto ke sini";
  if (err) err.textContent = why;
  apply();
  pump();
}
function pump() {
  if (flying || !queue.length) return;
  flying = queue.shift();
  clearTimeout(timer);
  // A lost answer must not block the page; uploads wait up to 120 s before releasing it.
  if (flying.type === "upload") {
    const id = uploadId;
    timer = setTimeout(() => { if (uploadId === id) failUpload(); }, UPLOAD_MS);
  } else {
    timer = setTimeout(() => { flying = null; sent = {}; pump(); }, 8000);
  }
  trigger(flying.type === "upload" ? "measure" : "act", flying);
}
// The hole whose details are open, or null; the photo marks it.
function chosen() {
  const open = ui.drawer === "detail" && $(".hole-detail:not([hidden])");
  return open ? open.dataset.n : null;
}
function mark(n) {
  element.querySelectorAll("#pic .hole").forEach((g) => g.classList.toggle("on", g.dataset.n === n));
}

// The 3D view (solid.js) of the chosen hole, kept through re-renders for as long as its canvas lives.
let solid = null, drawnOn = null;
function showSolid() {
  const fig = $(".photo"), box = $(".solid"), on = ui.scene === "solid" && !!box;
  if (!fig) return;
  fig.classList.toggle("is3d", on);
  const press = (name, v) => element.querySelectorAll(`[data-ui=${name}]`).forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.v === String(v))));
  press("scene", on ? "solid" : "photo"); press("look", ui.look);
  if (!on) return;
  const canvas = box.querySelector("canvas"), holes = JSON.parse(box.dataset.holes), hole = holes.find((h) => String(h.n) === ui.hole) || holes[0];
  if (drawnOn !== canvas) { solid && solid.free(); solid = solidView(canvas); drawnOn = canvas; }
  press("solid-hole", hole.n);
  box.querySelector(".solid-from").textContent = hole.source;
  box.querySelector(".solid-name").textContent = solid ? hole.label : "Browser ini tidak bisa menampilkan 3D.";
  canvas.setAttribute("aria-label", `Tampilan 3D: ${hole.label}. Panah memutar, tambah dan kurang memperbesar.`);
  $(".ramp").hidden = ui.look !== "deep";
  solid && solid.show(hole, { span: +box.dataset.span, deep: +box.dataset.deep }, ui.look === "deep")
    .catch(() => { box.querySelector(".solid-name").textContent = "Tampilan 3D gagal dimuat. Coba lagi."; });
}

function apply() {
  const cara = ui.view === "cara";
  $(".work").hidden = cara; $(".method").hidden = !cara;
  element.querySelectorAll("[data-ui^=tab-]").forEach((t) => {
    t.dataset.ui === "tab-" + ui.view ? t.setAttribute("aria-current", "page") : t.removeAttribute("aria-current");
  });
  // On the method tab the photo is out of sight, so the button that drops it is too.
  const again = $(".top .btn"); if (again) again.hidden = cara;
  // One photo at a time: a sample opened now would throw the running measurement away.
  for (const b of [$(".samples"), $(".drop label"), $("#photo")]) if (b) b.inert = ui.busy;
  const pic = $("#pic"); pic && pic.classList.toggle("hide-lines", !ui.lines);
  const lines = $("[data-ui=lines]"); if (lines) lines.checked = ui.lines;
  // Two side panels share one place: "detail" (Rincian) and "price"; ui.drawer names the open one.
  element.querySelectorAll(".drawer").forEach((d) => { d.hidden = d.dataset.drawer !== ui.drawer; });
  $(".scrim").hidden = !ui.drawer;
  // The open drawer is modal: nothing behind it can be clicked or reached with Tab.
  for (const behind of [$(".top"), $(".work")]) behind.inert = !!ui.drawer;
  // Details show one hole at a time; the choice survives the page's re-render.
  const blocks = [...element.querySelectorAll(".hole-detail")];
  if (blocks.length) {
    const want = blocks.some((b) => b.dataset.n === ui.hole) ? ui.hole : blocks[0].dataset.n;
    blocks.forEach((b) => { b.hidden = b.dataset.n !== want; });
    element.querySelectorAll("[data-ui=hole]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.n === want)));
  }
  mark(chosen());
  showSolid();
  // A refused rate and its reason go together: away from the field, it shows the rate in use.
  const rate = $("#rate-in");
  if (rate && rate !== document.activeElement) { rate.value = rate.defaultValue; $("#rate-err").textContent = ""; rate.removeAttribute("aria-invalid"); }
  element.querySelectorAll("[data-pop]").forEach((p) => { p.hidden = p.dataset.pop !== ui.pop; });
  if (ui.pop) place(ui.pop);
  if (ui.big) { const h = $("#big") || $("#start h1"); h && h.focus(); ui.big = false; }
}

function place(name) {
  const m = element.querySelector(`[data-pop="${name}"]`), b = element.querySelector(`[data-ui="${name}"]`);
  if (!m || !b) return;
  const r = b.getBoundingClientRect();
  m.style.left = Math.max(16, Math.min(r.left, innerWidth - m.offsetWidth - 24)) + "px";
  m.style.top = (r.bottom + 8 + m.offsetHeight <= innerHeight ? r.bottom + 8 : Math.max(64, r.top - m.offsetHeight - 8)) + "px";
}

function openPop(name, btn) {
  ui.pop = name; ui.opener = btn.dataset.ui; apply();
  const m = element.querySelector(`[data-pop="${name}"]`);
  (m.querySelector("input") || m.querySelector("button")).focus();
}
function close() {
  const back = ui.pop || (ui.drawer === "price" ? "price" : ui.drawer ? "drawer" : null);
  ui.pop = null; ui.drawer = null; apply();
  const b = back && element.querySelector(`[data-ui="${back}"]`); b && b.focus();
}
function today() {
  const d = new Date(), p = (x) => String(x).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
}

element.addEventListener("click", (ev) => {
  const act = ev.target.closest("[data-act]");
  if (act) { send(act.dataset.act, act.dataset.id ? { id: act.dataset.id } : {}); return; }
  const u = ev.target.closest("[data-ui]"); if (!u || u.matches("input")) return;
  const k = u.dataset.ui;
  if (k === "drawer" || k === "price") {
    ui.drawer = k === "price" ? "price" : "detail"; ui.pop = null; apply();
    $(`.drawer[data-drawer="${ui.drawer}"] [data-ui=close]`).focus();
  }
  else if (k === "hole") { ui.hole = u.dataset.n; apply(); }
  else if (k === "scene") { ui.scene = u.dataset.v; apply(); }
  else if (k === "solid-hole") { ui.hole = u.dataset.v; apply(); }
  else if (k === "look") { ui.look = u.dataset.v; apply(); }
  else if (k === "solid-reset") solid && solid.reset();
  else if (k === "close") close();
  else if (k === "menu") openPop(k, u);
  else if (k === "rate") { ui.pop = null; ui.drawer = "detail"; apply(); $("#rate-in") && $("#rate-in").focus(); }
  else if (k === "csv") {
    const loc = $("[data-k=loc]").value.trim().replace(/^[=+\-@]/, "'$&").replace(/"/g, '""');
    const text = $(".csv-data").value.replaceAll("__DATE__", today()).replaceAll("__LOC__", () => `"${loc}"`);
    const url = URL.createObjectURL(new Blob(["﻿" + text.replace(/\n/g, "\r\n")], { type: "text/csv" }));
    Object.assign(document.createElement("a"), { href: url, download: `infrasight_${element.querySelector(".ws-root").dataset.sample}_${today()}.csv` }).click();
    setTimeout(() => URL.revokeObjectURL(url), 1000); close();
  } else if (k === "pdf") {
    $("#print-head").textContent = `Laporan InfraSight · ${$("[data-k=loc]").value.trim() || "lokasi belum diisi"} · diunduh ${today()}`;
    ui.pop = null; apply(); window.print();
  }
});

element.addEventListener("change", (ev) => {
  const t = ev.target;
  if (t.id === "photo") { const file = t.files[0]; t.value = ""; sendFile(file); }
  else if (t.name === "surf") send("surface", { value: t.value });
  else if (t.matches(".holes input[data-n]")) send("toggle", { n: +t.dataset.n, on: t.checked });
  else if (t.dataset.ui === "lines") { ui.lines = t.checked; apply(); }
  else if (t.id === "rate-in") {
    // Whole rupiah, with or without dots. Stripping every non-digit once read "600,5" as 6.005.
    const text = t.value.trim(), whole = /^(Rp\s*)?(\d+|\d{1,3}(\.\d{3})+)$/i.test(text), v = whole ? +text.replace(/\D/g, "") : 0;
    const wrong = !whole ? "Tulis angka bulat, misalnya 600.000." : !v || v > 10000000 ? "Isi tarif antara Rp 1 dan Rp 10.000.000 per m²." : "";
    $("#rate-err").textContent = wrong;
    wrong ? t.setAttribute("aria-invalid", "true") : t.removeAttribute("aria-invalid");
    if (wrong) return;
    if (String(v) === t.defaultValue.replace(/\D/g, "")) t.value = t.defaultValue; // no change, so no round trip
    else send("rate", { value: v });
  }
});

// Gradio redraws by walking the old and the new page side by side, so a field can be thrown away, or
// turned into another one, under the user's hands. The field in use (by data-k), with what is typed in
// it, is remembered and put back after each redraw.
let held = null;
const hold = (t) => { held = t.dataset.k ? { t, k: t.dataset.k, text: t.value, typed: false } : null; };
element.addEventListener("focusin", (ev) => { if (!held || held.t !== ev.target) hold(ev.target); });
element.addEventListener("input", (ev) => { if (held && held.t === ev.target && held.t.selectionStart !== null) { held.text = ev.target.value; held.typed = true; } });
element.addEventListener("focusout", (ev) => {
  const t = ev.target, k = t.dataset.k;
  // Later, because a redraw takes the focus away too, and that is not the user leaving.
  if (k) setTimeout(() => {
    if (!t.isConnected || t.dataset.k !== k || document.activeElement === t) return;
    if (held && held.k === k) held = null;
    if (t.dataset.depth) takeDepth(t);
  });
});
function putBack() {
  if (!held || (held.t === document.activeElement && held.t.dataset.k === held.k)) return;
  const t = element.querySelector(`[data-k="${held.k}"]`), { text, typed } = held;
  if (!t) { held = null; return; }
  held.t = t;
  if (typed) t.value = text;
  t.focus();
  if (typed) t.setSelectionRange(text.length, text.length);
}

// A typed depth, taken when its field is left or on Enter. `sent` holds what is on its way.
let sent = {};
function takeDepth(t) {
  const text = t.value.trim(), cm = +text.replace(",", "."), k = t.dataset.k, ok = !text || (/^\d{1,2}([.,]\d)?$/.test(text) && cm > 0 && cm <= 50);
  $("#depth-err").textContent = ok ? "" : "Tulis dalam cm, 0,1 sampai 50, misalnya 4,5.";
  ok ? t.removeAttribute("aria-invalid") : t.setAttribute("aria-invalid", "true");
  if (!ok || text === (sent[k] ?? t.defaultValue)) return;
  sent[k] = text;
  if (held && held.k === k) held.typed = false;
  send("depth", { n: +t.dataset.depth, value: text });
}
element.addEventListener("keydown", (ev) => { if (ev.key === "Enter" && ev.target.dataset.depth) takeDepth(ev.target); });

element.addEventListener("mouseover", (ev) => {
  const src = ev.target.closest("tr[data-n], #pic .hole"), n = src ? src.dataset.n : null;
  mark(n || chosen());
  element.querySelectorAll(".holes tbody tr").forEach((tr) => tr.classList.toggle("on", tr.dataset.n === n));
});
element.addEventListener("mousedown", (ev) => {
  if (ui.pop && !ev.target.closest("[data-pop]") && !ev.target.closest(`[data-ui="${ui.pop}"]`)) {
    const back = element.querySelector(`[data-ui="${ui.pop}"]`);
    ui.pop = null; apply();
    if (!ev.target.closest("button, a, input, label")) setTimeout(() => back && back.focus());
  }
});
// The tabs are plain links to #ukur and #cara, so Back, reload and a shared link all work.
window.addEventListener("hashchange", () => {
  ui.view = tab(); ui.drawer = null; ui.pop = null; apply();
  const a = document.activeElement;
  if (!a || a === document.body || !a.offsetParent) { const h = ui.view === "cara" ? $(".method h1") : $("#big") || $("#start h1"); h && h.focus(); }
});
document.addEventListener("keydown", (ev) => { if (ev.key === "Escape" && (ui.pop || ui.drawer)) close(); });
// The photo goes up through Gradio's upload(); Python gets only the server path and checks it.
async function sendFile(file) {
  const err = $(".drop-err"), title = $(".drop-title");
  if (!file || !err || ui.busy) return;
  if (!/^image\/(jpeg|png)$/.test(file.type)) { err.textContent = "File ini tidak bisa dibaca. Kirim foto JPG atau PNG."; return; }
  if (file.size > 10 * 1024 * 1024) { err.textContent = "Foto lebih dari 10 MB. Kirim foto yang lebih kecil."; return; }
  const id = ++uploadId;
  err.textContent = ""; title.textContent = "Mengukur foto…"; ui.busy = true; apply();
  clearTimeout(timer); timer = setTimeout(() => { if (uploadId === id) failUpload(); }, UPLOAD_MS);
  try {
    const { path } = await upload(file);
    if (uploadId !== id || !ui.busy) return;
    send("upload", { path });
  } catch (e) {
    if (uploadId === id) failUpload("Foto gagal dikirim. Coba lagi.");  // the photo never left; it may be the visitor's own connection
  }
}
window.addEventListener("infrasight-fail", () => { if (flying && flying.type === "upload") failUpload(); });
// On a cut connection Gradio 6.17.3 skips .failure() and moves status-tracker from pending back to
// complete without delivering a new value; release the page if no matching value arrived.
const tracker = element.parentElement?.parentElement?.querySelector('[data-testid="status-tracker"]');
let sawPending = false;
if (tracker) {
  new MutationObserver(() => {
    if (!flying || flying.type !== "upload") { sawPending = false; return; }
    if (tracker.querySelector(".error")) { sawPending = false; failUpload(); return; }
    if (tracker.querySelector(".progress-text")) { sawPending = true; return; }
    if (sawPending) {
      sawPending = false;
      const cur = flying.seq;
      setTimeout(() => { if (flying && flying.type === "upload" && flying.seq === cur) failUpload(); }, 50);
    }
  }).observe(tracker, { childList: true, subtree: true });
}
const over = (on) => { const d = $(".drop"); d && d.classList.toggle("over", on); };
element.addEventListener("dragleave", (ev) => { if (!ev.relatedTarget || !ev.relatedTarget.closest || !ev.relatedTarget.closest(".drop")) over(false); });
element.addEventListener("drop", (ev) => { ev.preventDefault(); over(false); if ($(".drop")) sendFile(ev.dataTransfer.files[0]); });
element.addEventListener("dragover", (ev) => { ev.preventDefault(); over(!!ev.target.closest(".drop")); });

watch("value", () => {
  const root = $(".ws-root"), got = root ? +root.dataset.seq : 0;
  // A late answer after timeout must not overwrite a newer action or an upload in flight.
  if (got && ((got <= staleBefore && (flying || lastSeq > staleBefore)) || got < lastSeq)) {
    props.value = lastHtml;
    if (ui.busy) { const t = $(".drop-title"); if (t) t.textContent = "Mengukur foto…"; }
    apply();
    return;
  }
  if (got >= lastSeq) { lastSeq = got; lastHtml = props.value; }
  if (flying && got === flying.seq) {
    if (flying.type === "upload") ui.busy = false;
    clearTimeout(timer); timer = null; flying = null;
  }
  // With nothing left to send, boxes show what Python counted: once clicked, a box ignores the
  // re-rendered "checked".
  if (!flying && !queue.length) {
    sent = {};
    element.querySelectorAll(".holes input[data-n], .seg input").forEach((i) => { i.checked = i.defaultChecked; });
    element.querySelectorAll(".holes .deep").forEach((i) => { if (!held || held.k !== i.dataset.k) i.value = i.defaultValue; });
  }
  putBack();
  apply();
  pump();
});
apply();
