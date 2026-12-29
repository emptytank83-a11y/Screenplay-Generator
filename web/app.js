const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const v = $("#v"), page = $("#page"), paper = $("#paper"), tl = $("#tl"), dlg = $("#dlg");
const tc = (t, ms) => { t = Math.max(0, t || 0); const p = n => String(Math.floor(n)).padStart(2, "0"); return `${p(t / 3600)}:${p(t / 60 % 60)}:${p(t % 60)}` + (ms ? "." + String(Math.floor(t * 1000 % 1000)).padStart(3, "0") : ""); };

async function api(url, method = "GET", body) {
  const r = await fetch("/api/" + url, { method, headers: body ? { "Content-Type": "application/json" } : {}, body: body && JSON.stringify(body) });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(d.detail || r.statusText), { status: r.status });
  return d;
}
const attempt = f => async (...a) => { try { return await f(...a); } catch (e) { alert(e.message); } };

let D = null, mid = null, names = {}, byId = {}, mode = "roman", selected = null, poll = 0, jobs = [], hits = [], hit = -1;

// ---------- library ----------
async function library() {
  clearInterval(poll); v.pause(); v.removeAttribute("src"); v.load(); mid = D = null; selected = null;
  $("#desk").hidden = true; $("#library").hidden = false; $(".tools").hidden = true; $("#status").hidden = true; $("#title").textContent = "Screenplay Generator";
  history.replaceState(0, "", "#");
  const show = async () => {
    const l = await api("movies"), word = { running: "Processing", queued: "Waiting", paused: "Paused", failed: "Stopped with an error", done: "Ready" };
    $("#movies").innerHTML = l.map(m => `<li><button class="open" data-id="${m.id}">${esc(m.title)}</button><span class="mono">${tc(m.meta.duration)}</span>
      <span class="${m.state == "failed" ? "bad" : ""}">${word[m.state]}${m.state == "done" ? "" : `, ${m.done} of ${m.stages} steps`}</span><button data-del="${m.id}">Remove</button></li>`).join("");
  };
  await show(); poll = setInterval(show, 3000);
}
$("#movies").onclick = attempt(async e => {
  const d = e.target.dataset;
  if (d.id) open(+d.id);
  if (d.del && confirm("Remove this movie and its screenplay from the workstation? A movie opened in place keeps its original file.")) { await api("movies/" + d.del, "DELETE"); library(); }
});
const langs = () => $("#langs").value.toLowerCase().split(/[\s,]+/).filter(Boolean);
$("#open").onsubmit = async e => {
  e.preventDefault(); $("#err").textContent = "";
  try { open((await api("movies/open", "POST", { path: $("#path").value, languages: langs() })).id); } catch (x) { $("#err").textContent = x.message; }
};
function upload(f) {
  if (!f) return;
  const x = new XMLHttpRequest(), p = $("#up"); $("#err").textContent = ""; p.hidden = false; p.value = 0;
  x.open("PUT", `/api/movies/upload?name=${encodeURIComponent(f.name)}&languages=${langs().join(",")}`);
  x.upload.onprogress = e => p.value = e.loaded / e.total;
  x.onload = () => { p.hidden = true; const d = JSON.parse(x.responseText || "{}"); x.status < 300 ? open(d.id) : $("#err").textContent = d.detail || "Upload failed"; };
  x.onerror = () => { p.hidden = true; $("#err").textContent = "The upload was interrupted."; };
  x.send(f);
}
$("#file").onchange = e => upload(e.target.files[0]);
const drop = $("#drop");
drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = e => { e.preventDefault(); drop.classList.remove("over"); upload(e.dataTransfer.files[0]); };

// ---------- one movie ----------
const open = attempt(async id => {
  clearInterval(poll); mid = id; history.replaceState(0, "", "#" + id);
  $("#library").hidden = true; $("#desk").hidden = false; $(".tools").hidden = false; $("#status").hidden = false;
  await reload(); await tick(); poll = setInterval(tick, 1500);
});
async function reload() {
  D = await api(`movies/${mid}/doc`);
  $("#title").textContent = D.movie.title;
  names = Object.fromEntries(D.characters.map(c => [c.id, c.name])); byId = Object.fromEntries(D.elements.map(e => [e.id, e]));
  $("#wait").hidden = D.movie.ready;
  if (D.movie.ready && !v.src.endsWith(`/api/movies/${mid}/video`)) v.src = `/api/movies/${mid}/video`;
  $("#cc").querySelectorAll("[data-x]").forEach(o => o.remove());
  D.movie.subs.forEach(s => $("#cc").insertAdjacentHTML("beforeend", `<option data-x value="embedded:${s.i}">In the file: ${esc(s.title || s.lang || s.i + 1)}</option>`));
  const keep = $("#who").value;
  $("#who").innerHTML = `<option value="">All characters</option>` + D.characters.map(c => `<option value="${c.id}">${esc(c.name)}</option>`).join(""); $("#who").value = names[keep] ? keep : "";
  render(); draw(); subs();
}
async function tick() {
  const was = jobs.filter(j => j.status == "done").map(j => j.stage).join(), id = mid;
  jobs = await api(`movies/${mid}/jobs`).catch(() => jobs);
  if (id != mid) return;
  const run = jobs.find(j => j.status == "running"), bad = jobs.find(j => j.status == "failed"), done = jobs.filter(j => j.status == "done");
  $("#status").textContent = run ? `${run.label}, ${Math.floor(run.progress * 100)}%` : bad ? `Stopped: ${bad.label}` : done.length == jobs.length ? "Processing finished" : jobs.some(j => j.status == "queued") ? "Waiting" : "Paused";
  $("#status").className = bad && !run ? "bad" : "";
  const now = done.map(j => j.stage).join();
  if (was && was != now && !page.querySelector("[contenteditable]")) await reload();
  if (dlg.open && dlg.dataset.k == "jobs") showJobs();
}

// ---------- screenplay ----------
const fill = (t, intro = []) => { const s = new Set(intro); return (t || "").replace(/\{c(\d+)\}/g, (_, c) => { const n = names[c] || "SOMEONE"; if (s.delete(+c)) return n; return n.toLowerCase().replace(/(^|[\s'-])\S/g, x => x.toUpperCase()); }); };
const lineOf = e => e.type == "dialogue" ? (mode == "roman" ? e.roman : e.native) || "" : fill(e.text, e.data.intro);
function dialogueHTML(e) {
  const t = lineOf(e), ws = (e.data.words || []).filter(w => w.p < .45);
  if (e.status == "user_verified" || !ws.length) return esc(t);
  const weak = new Set(ws.map(w => ((mode == "roman" ? w.r : null) || w.n).toLowerCase().trim()));
  return t.split(/(\s+)/).map(w => weak.has(w.toLowerCase().replace(/[.?!,]+$/, "")) ? `<span class="unsure" title="Unclear in the audio">${esc(w)}</span>` : esc(w)).join("");
}
function elementHTML(e, prev) {
  const weak = e.status == "needs_review" ? " weak" : "", t = `<span class="t">${tc(e.start)}</span>`;
  if (e.type != "dialogue") return `<div class="el ${e.type}${weak}" data-id="${e.id}">${t}<span class="body">${esc(lineOf(e))}</span></div>`;
  const join = prev && prev.type == "dialogue" && prev.char_id && prev.char_id == e.char_id;
  return `<div class="el dialogue${weak}${join ? " join" : ""}" data-id="${e.id}">${t}<div class="cue">${esc(names[e.char_id] || "UNKNOWN SPEAKER")}${e.ext ? ` (${esc(e.ext)})` : ""}</div>${e.paren && !(join && prev.paren == e.paren) ? `<div class="par">(${esc(e.paren)})</div>` : ""}<div class="say body">${dialogueHTML(e)}</div></div>`;
}
function render() {
  const g = {}; D.elements.forEach(e => (g[e.scene_id] ??= []).push(e));
  page.innerHTML = D.scenes.map(s => `<div class="sc" data-n="${s.n}">${(g[s.id] || []).map((e, i, a) => elementHTML(e, a[i - 1])).join("")}</div>`).join("")
    || `<p class="empty">The screenplay appears here when reconstruction finishes. The button at the top shows each step.</p>`;
  const weak = D.elements.filter(e => e.status == "needs_review").length;
  $("#review").textContent = weak ? `Review ${weak}` : "Nothing to review"; $("#review").disabled = !weak;
  const q = D.questions.length; $("#ask").hidden = !q;
  $("#ask").innerHTML = q ? `<span><b>${q} quick question${q == 1 ? "" : "s"}</b> about what I was least sure of. Your answers correct the script.</span><button class="main" id="b-ask">Answer</button>` : "";
  if (q) $("#b-ask").onclick = () => quiz();
  live = new Set(); filter(); search(false); sync(true);
}
const node = id => page.querySelector(`[data-id="${id}"]`);
function filter() {
  const w = +$("#who").value; page.classList.toggle("dimmed", !!w);
  page.querySelectorAll(".keep").forEach(n => n.classList.remove("keep"));
  if (w) D.elements.forEach(e => (e.char_id == w || e.type == "heading") && node(e.id)?.classList.add("keep"));
  draw();
}
$("#who").onchange = filter;
$("#roman").onclick = $("#native").onclick = e => { mode = e.target.id; $("#roman").ariaPressed = mode == "roman"; $("#native").ariaPressed = mode == "native"; render(); };

let live = new Set();
function current(t) { return D.elements.filter(e => e.type != "transition" && e.start <= t && e.end > t && (e.type != "heading" || t < e.start + 1.5)); }
function sync(force) {
  if (!D) return;
  const t = v.currentTime, now = current(t), ids = new Set(now.map(e => e.id));
  if (force || ids.size != live.size || [...ids].some(i => !live.has(i))) {
    live.forEach(i => node(i)?.classList.remove("now")); ids.forEach(i => node(i)?.classList.add("now"));
    const lead = now.filter(e => e.type == "dialogue").at(-1) || now.at(-1);
    if (lead && $("#follow").checked && !page.querySelector("[contenteditable]")) reveal(lead.id);
    live = ids;
  }
  $("#clock").textContent = `${tc(t, true)} / ${tc(D.movie.duration)}`;
  const s = sceneAt(t); $("#where").textContent = s ? `Scene ${s.n} of ${D.scenes.length}: ${heading(s)}` : "";
  tl.ariaValueNow = Math.round(t); tl.ariaValueMax = Math.round(D.movie.duration); tl.ariaValueText = tc(t);
}
const heading = s => D.elements.find(e => e.scene_id == s.id && e.type == "heading")?.text || "";
const sceneAt = t => D.scenes.findLast(s => s.start <= t + .001);
function reveal(id, glide = true) {
  const n = node(id); if (!n) return;
  // Scenes off screen are laid out lazily, so their height is an estimate: jump first when far away, then settle exactly.
  const go = () => { const a = n.getBoundingClientRect(), b = paper.getBoundingClientRect(); return a.top - b.top - b.height * .35; };
  const far = Math.abs(go()) > paper.clientHeight * 1.5; paper.classList.toggle("glide", glide && !far);
  paper.scrollTop += go();
  if (far) requestAnimationFrame(() => paper.scrollTop += go());
}
const seek = t => { v.currentTime = Math.min(Math.max(0, t), D.movie.duration - .01); sync(); draw(); };

page.onclick = e => {
  const n = e.target.closest(".el"); if (!n || n.querySelector("[contenteditable]")) return;
  const el = byId[n.dataset.id]; seek(el.start + .01); select(el);
};
page.ondblclick = e => { const n = e.target.closest(".el"); if (n) edit(byId[n.dataset.id]); };

function edit(el) {
  const b = node(el.id).querySelector(".body");
  if (b.isContentEditable) return;
  v.pause(); b.textContent = el.type == "dialogue" ? lineOf(el) : fill(el.text, (el.text.match(/\d+(?=\})/g) || []).map(Number));
  const before = b.textContent; b.contentEditable = "plaintext-only"; b.focus();
  const end = attempt(async save => {
    b.onblur = b.onkeydown = null; const t = b.textContent.trim(); b.removeAttribute("contenteditable");
    if (save && t && t != before) await change(el, { [el.type == "dialogue" ? mode : "text"]: t }); else redraw(el);
  });
  b.onblur = () => end(true);
  b.onkeydown = k => { k.stopPropagation(); if (k.key == "Escape") end(false); if (k.key == "Enter" && !k.shiftKey) { k.preventDefault(); end(true); } };
}
async function change(el, body) {
  try { Object.assign(el, await api("elements/" + el.id, "PATCH", body)); } finally { redraw(el); }
  if (selected == el) select(el);
}
function redraw(el) {
  const i = D.elements.indexOf(el);
  [el, D.elements[i + 1]].forEach(e => { if (!e) return; const p = D.elements[D.elements.indexOf(e) - 1]; const n = node(e.id); if (n) n.outerHTML = elementHTML(e, p?.scene_id == e.scene_id ? p : null); });
  const weak = D.elements.filter(e => e.status == "needs_review").length; $("#review").textContent = weak ? `Review ${weak}` : "Nothing to review"; $("#review").disabled = !weak;
  live = new Set(); sync(true); draw();
}
const LABEL = { user_verified: "Approved by you", auto_verified: "Passed automatic checks", needs_review: "Needs review", unverified: "Not checked yet" };
function select(el) {
  selected = el; const d = el.data, box = $("#info"); box.hidden = false;
  const rows = [["Time", `${tc(el.start, true)} to ${tc(el.end, true)}`], ["Status", `${LABEL[el.status]}, confidence ${Math.round(el.confidence * 100)}%`]];
  if (d.checks) rows.push(["Checks", Object.entries(d.checks).map(([k, x]) => `${k} ${Math.round(x * 100)}%`).join(", ")]);
  if (el.type == "dialogue") rows.push([mode == "roman" ? "Native script" : "Romanized", mode == "roman" ? el.native : el.roman], ["Language", el.lang]);
  if (d.notes?.length) rows.push(["Notes", d.notes.join(". ")]);
  box.innerHTML = `<div class="rowx">${el.type == "dialogue" ? `<label>Speaker <select id="i-who"><option value="">Unknown</option>${D.characters.map(c => `<option value="${c.id}"${c.id == el.char_id ? " selected" : ""}>${esc(c.name)}</option>`).join("")}<option value="new">New character…</option></select></label>
      <label>Extension <select id="i-ext">${["", "O.S.", "V.O."].map(x => `<option${x == (el.ext || "") ? " selected" : ""}>${x}</option>`).join("")}</select></label>
      <label>Parenthetical <input id="i-par" size="14" value="${esc(el.paren)}"></label>` : ""}
      <button id="i-edit">Edit text</button>${el.status != "user_verified" ? `<button id="i-ok" class="main">Approve</button>` : ""}<span class="gap"></span><button id="i-x">Close</button></div>
    <dl>${rows.map(([k, x]) => `<dt>${k}</dt><dd>${esc(x)}</dd>`).join("")}</dl>`;
  $("#i-x").onclick = () => { box.hidden = true; selected = null; };
  $("#i-edit").onclick = () => edit(el);
  if ($("#i-ok")) $("#i-ok").onclick = attempt(() => change(el, { status: "user_verified" }));
  if (el.type != "dialogue") return;
  $("#i-who").onchange = attempt(async e => {
    let id = e.target.value;
    if (id == "new") { const n = prompt("Name of the new character"); if (!n) return select(el); id = (await api(`movies/${mid}/characters`, "POST", { name: n })).id; await change(el, { char_id: id }); return reload(); }
    await change(el, { char_id: id ? +id : null });
  });
  $("#i-ext").onchange = attempt(e => change(el, { ext: e.target.value || null }));
  $("#i-par").onchange = attempt(e => change(el, { paren: e.target.value.replace(/^\(|\)$/g, "").trim() || null }));
}
$("#review").onclick = () => {
  const l = D.elements.filter(e => e.status == "needs_review"), i = D.elements.indexOf(selected), n = l.find(e => D.elements.indexOf(e) > i) || l[0];
  if (n) { seek(n.start + .01); select(n); reveal(n.id); }
};

// ---------- search: CSS highlights would skip lazily rendered scenes, so matching runs on the data ----------
function search(jump = true) {
  const q = $("#q").value.trim().toLowerCase();
  page.querySelectorAll("mark").forEach(m => { const p = m.parentNode; m.replaceWith(...m.childNodes); p.normalize(); });
  hits = !q ? [] : D.elements.filter(e => (lineOf(e) + " " + (e.type == "dialogue" ? (names[e.char_id] || "") + " " + (mode == "roman" ? e.native : e.roman) : "")).toLowerCase().includes(q));
  hits.forEach(e => {
    const w = document.createTreeWalker(node(e.id), 4), ns = []; while (w.nextNode()) ns.push(w.currentNode);
    ns.forEach(n => { const i = n.data.toLowerCase().indexOf(q); if (i < 0) return; const r = document.createRange(); r.setStart(n, i); r.setEnd(n, i + q.length); r.surroundContents(document.createElement("mark")); });
  });
  if (jump) { hit = -1; step(1); } else $("#hits").textContent = q ? `${hits.length}` : "";
}
function step(d) {
  if (!hits.length) { $("#hits").textContent = $("#q").value ? "0" : ""; return; }
  hit = (hit + d + hits.length) % hits.length; page.querySelector("mark.cur")?.classList.remove("cur");
  node(hits[hit].id).querySelector("mark")?.classList.add("cur"); $("#follow").checked = false; reveal(hits[hit].id); $("#hits").textContent = `${hit + 1}/${hits.length}`;
}
let typing; $("#q").oninput = () => { clearTimeout(typing); typing = setTimeout(search, 180); };
$("#q").onkeydown = e => { if (e.key == "Enter") { step(e.shiftKey ? -1 : 1); if (hits[hit]) seek(hits[hit].start + .01); } };

// ---------- player ----------
const toggle = () => v.paused ? v.play().catch(() => 0) : v.pause();
const frame = n => { v.pause(); const f = D.movie.fps; seek((Math.floor(v.currentTime * f + .01) + n + .5) / f); };
const scene = n => { const s = sceneAt(v.currentTime), i = D.scenes.indexOf(s), back = n < 0 && v.currentTime - s?.start > 2 ? 0 : n; const x = D.scenes[Math.max(0, i + back)]; if (x) seek(x.start + .01); };
$("#play").onclick = toggle; v.onclick = toggle;
v.onplay = v.onpause = () => { $("#play").textContent = v.paused ? "Play" : "Pause"; };
document.querySelectorAll("[data-step]").forEach(b => b.onclick = () => frame(+b.dataset.step));
$("#rate").onchange = e => v.playbackRate = +e.target.value;
$("#vol").oninput = e => v.volume = +e.target.value;
$("#full").onclick = () => document.fullscreenElement ? document.exitFullscreen() : $("#player").requestFullscreen();
$("#prev").onclick = () => scene(-1); $("#next").onclick = () => scene(1);
function subs() {
  v.querySelectorAll("track").forEach(t => t.remove());
  const [kind, i] = $("#cc").value.split(":"); if (!kind || !mid) return;
  const t = document.createElement("track"); t.kind = "subtitles"; t.default = true; t.src = `/api/movies/${mid}/subs.vtt?kind=${kind}&i=${i || 0}&_=${Date.now()}`; v.append(t); t.track.mode = "showing";
}
$("#cc").onchange = subs;
(function loop() { if (D && !v.paused) { sync(); draw(); } requestAnimationFrame(loop); })();
v.onseeked = () => { sync(); draw(); };

const KEYS = [["Space / K", "Play or pause"], ["← / →", "Back or forward 5 seconds"], [", / .", "One frame back or forward"], ["[ / ]", "Previous or next scene"], ["− / +", "Slower or faster"], ["B", "Bookmark this moment"], ["N", "Romanized or native script"], ["R", "Next line to review"], ["C", "Subtitles"], ["F", "Fullscreen"], ["/", "Search"], ["Double-click", "Edit a line"]];
document.addEventListener("keydown", e => {
  if (!D || dlg.open || e.ctrlKey || e.metaKey || e.altKey || /INPUT|SELECT|TEXTAREA/.test(e.target.tagName) || e.target.isContentEditable) return;
  if (e.key == " " && e.target.tagName == "BUTTON") return;
  const r = $("#rate"), f = {
    " ": toggle, k: toggle, ArrowLeft: () => seek(v.currentTime - 5), ArrowRight: () => seek(v.currentTime + 5), ",": () => frame(-1), ".": () => frame(1),
    "[": () => scene(-1), "]": () => scene(1), "-": () => { r.selectedIndex = Math.max(0, r.selectedIndex - 1); v.playbackRate = +r.value; }, "+": () => { r.selectedIndex = Math.min(r.length - 1, r.selectedIndex + 1); v.playbackRate = +r.value; },
    b: () => $("#mark").click(), n: () => $(mode == "roman" ? "#native" : "#roman").click(), r: () => $("#review").click(), f: () => $("#full").click(), "/": () => $("#q").focus(),
    c: () => { const s = $("#cc"); s.selectedIndex = (s.selectedIndex + 1) % s.length; subs(); }
  }[e.key.length == 1 ? e.key.toLowerCase() : e.key];
  if (f) { e.preventDefault(); f(); }
});

// ---------- timeline ----------
let from = 0, span = 1; const L = 96;
const PALETTE = ["#e0a33a", "#7fb2d6", "#c98bb9", "#8fbf7f", "#d98b6a", "#a9a1dd"];
function ranked() { const t = {}; D.appearances.forEach(a => t[a.char] = (t[a.char] || 0) + a.end - a.start); D.elements.forEach(e => { if (e.char_id) t[e.char_id] = (t[e.char_id] || 0) + e.end - e.start; }); const w = +$("#who").value; return D.characters.map(c => c.id).sort((a, b) => (b == w) - (a == w) || (t[b] || 0) - (t[a] || 0)); }
function draw() {
  if (!D || $("#desk").hidden) return;
  const W = tl.clientWidth, H = tl.clientHeight, r = devicePixelRatio, g = tl.getContext("2d");
  if (tl.width != W * r || tl.height != H * r) { tl.width = W * r; tl.height = H * r; }
  g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H);
  const dur = D.movie.duration || 1; span = Math.max(20, dur * Math.pow(Math.min(1, 20 / dur), +$("#zoom").value)); if (span > dur) span = dur;
  const t = v.currentTime; if (!drag && (t < from || t > from + span * .92)) from = t - span * .1; from = Math.min(Math.max(0, from), dur - span);
  const X = s => L + (s - from) / span * (W - L - 10), lane = (a, b, y, h, c) => { const x = X(a), w = Math.max(1, X(b) - x); if (x < W && x + w > L) { g.fillStyle = c; const x0 = Math.max(L, x); g.fillRect(x0, y, x + w - x0, h); } };
  g.font = "11px Segoe UI, sans-serif"; g.textBaseline = "middle";
  const label = (s, y, c = "#9a9d9f") => { g.fillStyle = c; g.fillText(s.length > 13 ? s.slice(0, 12) + "…" : s, 8, y); };
  label("Scenes", 13); label("Shots", 34); label("Dialogue", 50);
  D.scenes.forEach((s, i) => {
    lane(s.start, s.end, 4, 18, i % 2 ? "#3f4449" : "#53595f"); const x = Math.max(L, X(s.start)), w = X(s.end) - x;
    if (w > 22 && x < W) { g.save(); g.beginPath(); g.rect(x, 4, w - 3, 18); g.clip(); g.fillStyle = "#e6e6e2"; g.fillText(`${s.n}  ${w > 70 ? heading(s) : ""}`, x + 5, 13); g.restore(); }
  });
  const dense = (W - L) / Math.max(1, D.shots.length * span / dur) < 3;
  D.shots.forEach(s => { const x = X(s.start); if (x >= L && x < W) { g.fillStyle = dense ? "#6b7075" : "#a5a9ac"; g.fillRect(x, 28, 1, 12); } });
  const people = ranked(), col = Object.fromEntries(people.map((c, i) => [c, PALETTE[i % PALETTE.length]]));
  D.elements.forEach(e => { if (e.type == "dialogue") lane(e.start, e.end, 45, 10, e.status == "needs_review" ? "#e2725b" : "#b9bcb8"); });
  const rows = Math.max(0, Math.floor((H - 82) / 14)); people.slice(0, rows).forEach((c, i) => {
    const y = 64 + i * 14; label(names[c], y + 5);
    D.appearances.forEach(a => a.char == c && lane(a.start, a.end, y, 5, col[c] + "88")); D.elements.forEach(e => e.type == "dialogue" && e.char_id == c && lane(e.start, e.end, y + 5, 5, col[c]));
  });
  g.fillStyle = "#9a9d9f"; const unit = [1, 2, 5, 10, 30, 60, 120, 300, 600, 1800, 3600].find(u => u / span * (W - L) > 74) || 3600;
  for (let s = Math.ceil(from / unit) * unit; s < from + span; s += unit) { g.fillRect(X(s), H - 16, 1, 4); g.fillText(tc(s), X(s) + 3, H - 7); }
  D.bookmarks.forEach(b => { const x = X(b.t); if (x >= L) { g.fillStyle = "#e0a33a"; g.beginPath(); g.moveTo(x - 5, 0); g.lineTo(x + 5, 0); g.lineTo(x, 9); g.fill(); g.fillRect(x, 0, 1, H - 16); } });
  g.fillStyle = "#fff"; const x = X(t); if (x >= L) g.fillRect(x - .5, 0, 2, H - 14);
}
let drag = false; const at = e => { const r = tl.getBoundingClientRect(); return from + Math.max(0, e.clientX - r.left - L) / (r.width - L - 10) * span; };
const markAt = e => D.bookmarks.find(b => Math.abs((b.t - at(e)) / span * (tl.clientWidth - L)) < 7);
tl.onpointerdown = e => { const y = e.clientY - tl.getBoundingClientRect().top, b = y < 12 && markAt(e); if (b) return note(b); drag = true; tl.setPointerCapture(e.pointerId); seek(at(e)); };
tl.onpointermove = e => {
  if (!D) return; if (drag) seek(at(e));
  const r = tl.getBoundingClientRect(), y = e.clientY - r.top, t = at(e), b = y < 12 && markAt(e), s = sceneAt(t), d = D.elements.find(x => x.type == "dialogue" && x.start <= t && x.end >= t), tip = $("#tip");
  tip.hidden = false; tip.textContent = b ? `Bookmark: ${b.note || "no note"}` : `${tc(t)}  ${y > 42 && d ? `${names[d.char_id] || "?"}: ${lineOf(d)}` : s ? heading(s) : ""}`;
  tip.style.left = Math.min(e.clientX - r.left + 12, r.width - tip.offsetWidth - 4) + "px"; tip.style.top = Math.max(0, y - 34) + "px";
};
tl.onpointerup = () => { drag = false; draw(); }; tl.onpointerleave = () => $("#tip").hidden = true;
tl.addEventListener("wheel", e => { e.preventDefault(); if (e.ctrlKey) $("#zoom").value = +$("#zoom").value - Math.sign(e.deltaY) * .05; else from += (e.deltaY + e.deltaX) / 800 * span; drag = true; draw(); drag = false; }, { passive: false });
$("#zoom").oninput = () => { from = v.currentTime - span / 2; draw(); };
new ResizeObserver(draw).observe(tl);
$("#mark").onclick = attempt(async () => { const t = v.currentTime, r = await api(`movies/${mid}/bookmarks`, "POST", { t }); const b = { id: r.id, t, note: "" }; D.bookmarks.push(b); draw(); note(b); });
function note(b) {
  modal("note", `Bookmark at ${tc(b.t)}`, `<label>Note <input id="n-t" style="width:100%" value="${esc(b.note)}"></label><div><button class="main" id="n-ok">Save</button> <button id="n-go">Go there</button> <button id="n-del">Delete</button></div>`);
  const save = attempt(async () => { b.note = $("#n-t").value; await api("bookmarks/" + b.id, "PATCH", { note: b.note }); dlg.close(); });
  $("#n-t").focus(); $("#n-ok").onclick = save; $("#n-t").onkeydown = e => e.key == "Enter" && save(); $("#n-go").onclick = () => { seek(b.t); dlg.close(); };
  $("#n-del").onclick = attempt(async () => { await api("bookmarks/" + b.id, "DELETE"); D.bookmarks = D.bookmarks.filter(x => x != b); dlg.close(); draw(); });
}
const sp = $("#split-x"), setLeft = p => $("#desk").style.setProperty("--left", Math.min(75, Math.max(25, p)) + "%");
sp.onpointerdown = e => { sp.setPointerCapture(e.pointerId); sp.onpointermove = m => setLeft(m.clientX / innerWidth * 100); }; sp.onpointerup = () => sp.onpointermove = null;
sp.onkeydown = e => { const p = sp.offsetLeft / innerWidth * 100; if (e.key == "ArrowLeft") setLeft(p - 2); if (e.key == "ArrowRight") setLeft(p + 2); e.stopPropagation(); };

// ---------- dialogs ----------
function modal(k, title, html) { dlg.dataset.k = k; $("#dlg-in").innerHTML = `<div class="top"><h2>${esc(title)}</h2><button data-close>Close</button></div>${html}`; if (!dlg.open) dlg.showModal(); }
dlg.onclick = e => { if (e.target == dlg || "close" in e.target.dataset) dlg.close(); const t = e.target.dataset.go; if (t !== undefined) { seek(+t + .01); dlg.close(); } };
$("#home").onclick = library;
$("#b-keys").onclick = () => modal("keys", "Keyboard shortcuts", `<table>${KEYS.map(([k, d]) => `<tr><td><kbd>${k}</kbd></td><td>${d}</td></tr>`).join("")}</table>`);

function showJobs() {
  const on = jobs.some(j => /running|queued/.test(j.status)), done = jobs.every(j => j.status == "done"), word = { queued: "Waiting", running: "Running", done: "Done", paused: "Paused", failed: "Failed" };
  modal("jobs", "Processing", `<div>${done ? "" : on ? `<button data-act="pause">Pause</button>` : `<button class="main" data-act="resume">Resume</button>`}</div>` + jobs.map(j =>
    `<div class="stage"><span>${esc(j.label)}</span><progress max="1" value="${j.status == "done" ? 1 : j.progress}"></progress><small class="${j.status == "failed" ? "bad" : ""}">${j.status == "done" ? "Done" + (j.finished && j.started ? ` in ${tc(j.finished - j.started)}` : "") : `${word[j.status]}. ${esc(j.message)}`}</small>${/done|failed/.test(j.status) ? `<button data-act="rerun" data-stage="${j.stage}" title="Run this step and everything after it again">Redo</button>` : "<span></span>"}</div>`).join(""));
}
$("#status").onclick = showJobs;
$("#dlg-in").onclick = attempt(async e => {
  const a = e.target.dataset.act; if (!a) return;
  const b = { action: a, stage: e.target.dataset.stage };
  try { await api(`movies/${mid}/process`, "POST", b); } catch (x) { if (x.status != 409 || !confirm(x.message + " Continue?")) { if (x.status != 409) throw x; return; } await api(`movies/${mid}/process`, "POST", { ...b, force: true }); }
  await tick(); showJobs();
});

$("#b-people").onclick = () => {
  const by = { user: "Named by you", dialogue: "Name heard in dialogue", appearance: "Name not heard yet", voice: "Heard but not matched to a face" };
  modal("people", "Characters", `<p>A new name replaces the old one everywhere. Give two entries the same name to merge them.</p>` + ranked().map(id => D.characters.find(c => c.id == id)).map(c => {
    const l = D.elements.filter(e => e.char_id == c.id), ev = c.data.evidence?.[0];
    return `<div class="person">${c.data.crop ? `<img src="/api/movies/${mid}/face/${esc(c.data.crop)}" alt="">` : `<span class="none"></span>`}<input value="${esc(c.name)}" data-c="${c.id}" aria-label="Name"><small>${by[c.named_by] || ""}${c.named_by == "appearance" && c.data.look ? `: ${esc(c.data.look)}` : ""}${ev ? `: <button class="link" data-go="${ev.t}">“${esc(ev.line)}”</button>` : ""}<br>${l.length} line${l.length == 1 ? "" : "s"}${c.data.screen ? `, on screen ${tc(c.data.screen)}` : ""}</small></div>`;
  }).join(""));
  $("#dlg-in").querySelectorAll("[data-c]").forEach(i => i.onchange = attempt(async () => {
    const id = i.dataset.c;
    try { await api("characters/" + id, "PATCH", { name: i.value }); } catch (x) { if (x.status != 409) { i.value = names[id]; throw x; } if (!confirm(x.message)) return i.value = names[id]; await api("characters/" + id, "PATCH", { name: i.value, merge: true }); }
    await reload(); $("#b-people").click();
  }));
};

$("#b-export").onclick = () => {
  modal("export", "Export", `<div style="display:grid;gap:8px"><label class="check"><input type="checkbox" id="x-s"> Timestamps</label><label class="check"><input type="checkbox" id="x-a"> Analysis notes</label>
    <label class="check"><input type="checkbox" id="x-n"${mode == "native" ? " checked" : ""}> Dialogue in native script</label></div>
    <div class="rowx">${[["pdf", "PDF"], ["fdx", "Final Draft"], ["fountain", "Fountain"], ["txt", "Plain text"], ["json", "JSON"], ["srt", "SRT"], ["vtt", "VTT"]].map(([f, n]) => `<button data-f="${f}">${n}</button>`).join(" ")}</div>
    <p style="color:var(--dim)">Subtitles always carry times. JSON always carries times, both scripts and confidence.</p>
    <h3>Film and script, side by side</h3><p>One MP4 to watch anywhere: the film on the left, the script moving with it on the right.</p><div class="rowx" id="side" aria-live="polite"></div>`);
  showSide();
  $("#dlg-in").querySelectorAll("[data-f]").forEach(b => b.onclick = () => location.href = `/api/movies/${mid}/export/${b.dataset.f}?stamps=${$("#x-s").checked}&annotations=${$("#x-a").checked}&native=${$("#x-n").checked}`);
};

// ---------- a few questions about what the app is least sure of ----------
function quiz() {
  const list = D.questions, done = []; let n = 0, step = 0;
  v.pause();
  dlg.addEventListener("close", attempt(async () => {  // closing early still sends what was answered
    if (!done.length) return;
    const r = await api(`movies/${mid}/answers`, "POST", done);
    await reload(); await tick();
    if (r.rewriting) showJobs();
  }), { once: true });
  const next = a => { done.push({ i: list[n].i, ...a }); n++; step = 0; n < list.length ? show() : dlg.close(); };
  const show = () => {
    const q = list[n], says = [fill(q.say), fill(q.other)];
    modal("quiz", `Question ${n + 1} of ${list.length}`, `<video id="q-v" src="/api/movies/${mid}/video#t=${q.start}" controls muted playsinline></video>`
      + (step < 2 ? `<p class="lead">${step ? "Then is it this?" : "Is this right?"}</p><p class="say">${esc(says[step])}</p>
        <div class="rowx"><button class="yes" id="q-y">✓ Correct</button><button class="no" id="q-n">✗ Wrong</button><span class="gap"></span><button class="link" id="q-s">Not sure, skip</button></div>`
      : `<form id="q-f"><label class="lead" for="q-t">Then what is really happening?</label><input id="q-t" maxlength="300" autocomplete="off" placeholder="e.g. He is drumming on the table with chopsticks">
        <div class="rowx"><button class="main">Save</button><span class="gap"></span><button type="button" class="link" id="q-s">Not sure, skip</button></div></form>`));
    const c = $("#q-v");
    c.onloadedmetadata = () => { c.currentTime = q.start; c.play().catch(() => {}); };
    c.ontimeupdate = () => { if (c.currentTime >= q.end || c.currentTime < q.start - .5) c.currentTime = q.start; };
    $("#q-s").onclick = () => next({ skip: true });
    if (step < 2) {
      $("#q-y").onclick = () => next(step ? { fact: says[1] } : { right: true });
      $("#q-n").onclick = () => { step++; show(); };
      $("#q-y").focus();
    } else {
      $("#q-t").focus();
      $("#q-f").onsubmit = e => { e.preventDefault(); const t = $("#q-t").value.trim(); if (t) next({ fact: t }); };
    }
  };
  show();
}

let sideTimer = 0;
const showSide = attempt(async () => {
  clearTimeout(sideTimer);
  const id = mid, s = await api(`movies/${id}/sidebyside`), box = $("#side");
  if (id != mid || !dlg.open || dlg.dataset.k != "export" || !box) return;
  const make = n => `<button data-side="POST">${n}</button>`;
  box.innerHTML = s.state == "running" ? `<progress max="1" value="${s.progress}" aria-label="Making the video"></progress> ${Math.floor(s.progress * 100)}% <button data-side="DELETE">Cancel</button>`
    : s.state == "done" ? `<a class="button" href="/api/movies/${id}/sidebyside.mp4">Download MP4</a> ${make("Make again")} <span style="color:var(--dim)">${(s.size / 1e6).toFixed(0)} MB, made ${esc(new Date(s.made * 1000).toLocaleString())}. Later edits need a new one.</span>`
    : (s.error ? `<span class="bad">${esc(s.error)}</span> ` : "") + make("Make video");
  box.querySelectorAll("[data-side]").forEach(b => b.onclick = attempt(async () => { b.disabled = true; try { await api(`movies/${id}/sidebyside`, b.dataset.side, b.dataset.side == "POST" ? { native: $("#x-n").checked } : undefined); } finally { showSide(); } }));
  if (s.state == "running") sideTimer = setTimeout(showSide, 1000);
});

$("#b-analysis").onclick = attempt(async () => {
  const { measured: m, reading: r } = await api(`movies/${mid}/analysis`), S = n => D.scenes.find(s => s.n == n), go = n => S(n) ? `<button class="link" data-go="${S(n).start}">scene ${n}</button>` : n;
  const sec = m.dialogue.reduce((a, d) => a + d.seconds, 0) || 1, max = Math.max(...m.pacing.map(p => p.duration), 1), list = o => Object.entries(o).map(([k, n]) => `${esc(k)} ${n}`).join(", ") || "none", sum = l => l.reduce((a, x) => a + x.end - x.start, 0);
  const spans = l => l.slice(0, 40).map(x => `<button class="link" data-go="${x.start}">${tc(x.start)}</button>`).join(" ") || "none";
  modal("analysis", "Analysis", `
    <h3>Dialogue by character</h3><table><tr><th>Character</th><th class="n">Share</th><th class="n">Time</th><th class="n">Lines</th><th class="n">Words</th><th class="n">Scenes</th></tr>${m.dialogue.map(d => `<tr><td>${esc(d.name)}</td><td class="n">${Math.round(d.seconds / sec * 100)}%</td><td class="n">${tc(d.seconds)}</td><td class="n">${d.lines}</td><td class="n">${d.words}</td><td class="n">${d.scenes}</td></tr>`).join("")}</table>
    <h3>Pacing: length of each scene</h3><div class="bars">${m.pacing.map(p => `<button data-go="${p.start}" style="height:${Math.max(3, p.duration / max * 100)}%" title="Scene ${p.n}: ${tc(p.duration)}, ${p.shots} shots, ${Math.round(p.dialogue * 100)}% dialogue" aria-label="Scene ${p.n}, ${tc(p.duration)}"></button>`).join("")}</div><p>Average shot length ${m.asl.toFixed(1)} seconds.</p>
    <h3>Shots</h3><p>Sizes, measured from faces: ${list(m.shot_sizes)}</p><p>Camera: ${list(m.camera)}</p>
    <h3>Recurring objects</h3><p>${m.motifs.map(x => `${esc(x.object)} (${x.scenes.length} scenes)`).join(", ") || "No object recurs in three or more scenes."}</p>
    <h3>Music and silence</h3><p>Music for ${tc(sum(m.music))}, starting at ${spans(m.music)}</p><p>Silence for ${tc(sum(m.silence))}, starting at ${spans(m.silence)}</p>
    <h3>Structure</h3>${r?.acts ? `<p style="color:var(--dim)">An interpretation by a local AI model, not a measurement.</p><table>${r.acts.map((a, i) => `<tr><td>Act ${i + 1}</td><td>${go(a.first_scene)} to ${go(a.last_scene)}</td><td>${esc(a.reason)}</td></tr>`).join("")}</table>
      <h3>Turning points</h3><table>${r.turning_points.map(t => `<tr><td>${go(t.scene)}</td><td>${esc(t.change)}</td></tr>`).join("")}</table>
      <h3>Character arcs</h3><table>${r.arcs.map(a => `<tr><td>${esc(a.character)}</td><td>${esc(a.change)}</td><td>${a.scenes.map(go).join(", ")}</td></tr>`).join("")}</table>` : `<p>${esc(r?.note || "Available when processing finishes.")}</p>`}`);
});

const want = +location.hash.slice(1); (await api("movies")).some(m => m.id == want) ? open(want) : library();
