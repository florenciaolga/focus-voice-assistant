const $ = (id) => document.getElementById(id);
const MAX_LINES = 60;
const NAMES = {
  "start": "START", "pause": "PAUSE", "continue": "CONTINUE", "break": "BREAK", "stop": "STOP",
  "status": "STATUS", "take-a-break": "TAKE A BREAK", "end-session": "END SESSION",
  "how-much-time": "HOW MUCH TIME", "add-five-minutes": "ADD FIVE MINUTES",
};

let ws = null;
let ctx = null;
let micReady = false;
let partialEl = null;
let lastListening = false;

function now() {
  return new Date().toLocaleTimeString("id-ID", { hour12: false });
}

function setStatus(text, dot) {
  $("status").textContent = text;
  $("dot").className = "dot " + (dot || "");
}

function trim(box) {
  while (box.children.length > MAX_LINES) box.removeChild(box.firstChild);
  box.scrollTop = box.scrollHeight;
}

function addLog(main, src) {
  const box = $("log");
  const row = document.createElement("div");
  row.className = "line";
  row.innerHTML = `<span class="t">${now()}</span>`;
  row.appendChild(document.createTextNode(main));
  if (src) {
    const s = document.createElement("div");
    s.className = "src";
    s.textContent = src;
    row.appendChild(s);
  }
  box.appendChild(row);
  trim(box);
}

function showPartial(text) {
  const box = $("transcript");
  if (!partialEl) {
    partialEl = document.createElement("div");
    partialEl.className = "line partial";
    box.appendChild(partialEl);
  }
  partialEl.textContent = text ? text + " …" : "…";
  trim(box);
}

function showFinal(text) {
  const box = $("transcript");
  if (partialEl) { partialEl.remove(); partialEl = null; }
  if (!text) return;
  const row = document.createElement("div");
  row.className = "line";
  row.textContent = text;
  box.appendChild(row);
  trim(box);
}

// ---- Akun ----
async function api(path, options) {
  const res = await fetch(path, options);
  if (res.status === 401) { location.href = "/login"; throw new Error("Belum login"); }
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
  return res.json();
}

async function loadUser() {
  const user = await api("/api/me");
  $("user-name").textContent = user.name;
  $("user-name").title = user.email;
}

$("logout").onclick = async () => {
  await fetch("/api/logout", { method: "POST" });
  location.href = "/login";
};

// ---- Catatan belajar (disimpan di database server, per pengguna) ----
let study = [];

async function loadStudy() {
  study = await api("/api/study");
  renderStudy();
}

function fmtMinutes(m) {
  const h = Math.floor(m / 60), r = Math.round(m % 60);
  if (!h) return `${r} menit`;
  return r ? `${h} jam ${r} menit` : `${h} jam`;
}

function renderStudy() {
  const total = study.reduce((s, e) => s + e.minutes, 0);
  $("study-total").textContent = fmtMinutes(total);

  const bySubject = {};
  for (const e of study) bySubject[e.subject] = (bySubject[e.subject] || 0) + e.minutes;
  const subjects = Object.entries(bySubject).sort((a, b) => b[1] - a[1]);
  const max = subjects.length ? subjects[0][1] : 1;
  const sbox = $("study-subjects");
  sbox.innerHTML = subjects.length ? "" : '<div class="empty">Belum ada catatan.</div>';
  for (const [name, mins] of subjects) {
    const row = document.createElement("div");
    row.className = "subj";
    row.innerHTML = `<span class="name"></span><span class="b"><div style="width:${(100 * mins / max).toFixed(0)}%"></div></span><span class="m">${fmtMinutes(mins)}</span>`;
    row.querySelector(".name").textContent = name;
    row.title = name;
    sbox.appendChild(row);
  }

  const lbox = $("study-list");
  lbox.innerHTML = study.length ? "" : '<div class="empty">Belum ada catatan.</div>';
  study.forEach((e, i) => {
    const row = document.createElement("div");
    row.className = "line entry";
    const when = new Date(e.time).toLocaleString("id-ID", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
    row.innerHTML = `<span><span class="t">${when}</span><span class="txt"></span></span><button class="x" title="Hapus">×</button>`;
    row.querySelector(".txt").textContent = `${e.subject} · ${fmtMinutes(e.minutes)}`;
    row.querySelector(".x").onclick = async () => {
      try {
        await api(`/api/study/${e.id}`, { method: "DELETE" });
        study = study.filter((x) => x.id !== e.id);
        renderStudy();
      } catch (err) { addLog("Gagal menghapus catatan: " + err.message); }
    };
    lbox.prepend(row);
  });
}

function addStudy(entry) {
  if (!entry || !entry.minutes) return;
  study.push(entry);
  renderStudy();
}

$("study-clear").onclick = async () => {
  if (!study.length || !confirm("Hapus semua catatan belajar?")) return;
  try {
    await api("/api/study", { method: "DELETE" });
    study = [];
    renderStudy();
  } catch (err) { addLog("Gagal menghapus catatan: " + err.message); }
};
renderStudy();

function sourceText(ev) {
  const src = ev.source === "model" ? "model sendiri" : "dari transcript";
  const parts = [src];
  if (ev.prob != null) parts.push(ev.prob.toFixed(2));
  if (ev.latency_ms != null) parts.push(Math.round(ev.latency_ms) + " ms");
  return parts.join(" · ");
}

function renderState(s) {
  const t = s.timer;
  const timer = $("timer");
  timer.className = "card timer " + t.mode;
  $("mode").textContent = t.label;
  $("clock").textContent = t.mode === "stopped" ? "--:--" : t.remaining;
  $("meta").textContent = `Total fokus ${t.focus_total} · ${t.breaks} break`;

  if (!micReady) return;
  if (s.listening) {
    setStatus(`Mendengarkan command (${s.listen_left.toFixed(1)} s)`, "listen");
  } else {
    setStatus(s.speech ? "Ada suara…" : 'Siap — ucapkan "focus"', "on");
  }
  const bar = $("listenbar");
  bar.classList.toggle("show", s.listening);
  bar.firstElementChild.style.width = s.listening ? (100 * s.listen_left / 6) + "%" : "100%";
  lastListening = s.listening;
}

function onMessage(msg) {
  switch (msg.type) {
    case "state": renderState(msg); break;
    case "transcript_partial": showPartial(msg.text); break;
    case "transcript_final":
      showFinal(msg.text);
      if (msg.study_log) {
        addLog(`CATATAN BELAJAR: ${msg.study_log.subject || "?"} ${fmtMinutes(msg.study_log.minutes || 0)}`, "dari transcript");
        addStudy(msg.study_entry);
      }
      break;
    case "wake": addLog('WAKE WORD "focus"', sourceText(msg)); break;
    case "command": addLog(`${NAMES[msg.label] || msg.label} → ${msg.result}`, sourceText(msg)); break;
    case "listen_timeout": addLog("Tidak ada command, kembali menunggu \"focus\""); break;
    case "timer_done": addLog(msg.text); break;
    case "error": addLog("ERROR: " + msg.text); break;
    case "auth_required": location.href = "/login"; break;
  }
}

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => { if (!micReady) setStatus("Menyiapkan mikrofon…"); sendMode(); };
  ws.onmessage = (e) => onMessage(JSON.parse(e.data));
  ws.onclose = (e) => {
    if (e.code === 4401) { location.href = "/login"; return; }
    setStatus("Terputus dari server, mencoba lagi…", "");
    setTimeout(connect, 1500);
  };
}

let currentMode = "always";
function sendMode() {
  if (ws && ws.readyState === 1) ws.send("mode:" + currentMode);
}
function setMode(m) {
  currentMode = m;
  $("m-always").classList.toggle("active", m === "always");
  $("m-wake").classList.toggle("active", m === "wake");
  sendMode();
}
$("m-always").onclick = () => setMode("always");
$("m-wake").onclick = () => setMode("wake");

async function startMic() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    try { ctx = new AudioContext({ sampleRate: 16000 }); } catch (e) { ctx = new AudioContext(); }
    await ctx.audioWorklet.addModule("/static/worklet.js");
    const node = new AudioWorkletNode(ctx, "pcm-sender", {
      processorOptions: { targetRate: 16000, chunkSamples: 1600 },
    });
    node.port.onmessage = (e) => {
      $("level").style.width = Math.min(100, e.data.peak * 140) + "%";
      if (ws && ws.readyState === 1) ws.send(e.data.pcm);
    };
    const mute = ctx.createGain();
    mute.gain.value = 0;
    ctx.createMediaStreamSource(stream).connect(node);
    node.connect(mute).connect(ctx.destination);
    micReady = true;
    if (ctx.state === "suspended") {
      $("overlay").style.display = "flex";
      setStatus("Klik halaman untuk mulai", "");
    } else {
      setStatus('Siap — ucapkan "focus"', "on");
    }
  } catch (err) {
    setStatus("Mikrofon tidak bisa dipakai", "");
    $("hint").innerHTML = `<span class="err">Mikrofon tidak bisa diakses (${err.name}). Izinkan akses mikrofon untuk situs ini lalu muat ulang halaman.</span>`;
  }
}

function resume() {
  if (ctx && ctx.state === "suspended") ctx.resume();
  $("overlay").style.display = "none";
}
document.addEventListener("click", resume);
document.addEventListener("keydown", resume);

loadUser().then(() => {
  loadStudy();
  connect();
  startMic();
}).catch(() => {});
