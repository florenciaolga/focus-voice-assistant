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

// ---------- buddy (maskot + balon ucapan) ----------
const RING_LEN = 2 * Math.PI * 98;
let lastTimer = null;
let lastMode = null;
let ringTotal = 0;
let bubbleUntil = 0;
let voiceOn = true;
try { voiceOn = localStorage.getItem("focus-voice") !== "off"; } catch (e) {}

const IDLE = {
  stopped: ["Hi! Just chilling for now ☁️", 'Say "focus", then "start" to begin.'],
  focus: ["Let's do this together 🌿", "Breathe slowly, you've got this."],
  paused: ["Taking a little pause…", 'Say "focus, continue" when you\'re ready.'],
  break: ["Break time ☕", "Drink some water, stretch a little~"],
};

function say(main, sub, chips, holdMs = 9000) {
  $("say").textContent = main;
  $("say-sub").textContent = sub || "";
  const box = $("chips");
  box.innerHTML = "";
  for (const [label, value] of chips || []) {
    const c = document.createElement("span");
    c.className = "chip";
    c.innerHTML = "<b></b>";
    c.firstChild.textContent = value;
    c.appendChild(document.createTextNode(label));
    box.appendChild(c);
  }
  const b = $("bubble");
  b.classList.remove("pop");
  void b.offsetWidth;
  b.classList.add("pop");
  setTimeout(() => b.classList.remove("pop"), 350);
  bubbleUntil = Date.now() + holdMs;
}

function toast(text) {
  const t = $("toast");
  t.textContent = text;
  t.classList.add("show");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.remove("show"), 3200);
}

function mmssWords(s) {
  const [m, sec] = s.split(":").map(Number);
  const mn = `${m} minute${m === 1 ? "" : "s"}`, sc = `${sec} second${sec === 1 ? "" : "s"}`;
  if (!m) return sc;
  return sec ? `${mn} ${sc}` : mn;
}

// Spoken phrases deliberately avoid the word "focus" so the speaker output can't trigger the wake word.
function speak(text) {
  if (!voiceOn || !("speechSynthesis" in window)) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  const voices = speechSynthesis.getVoices();
  const en = voices.find((v) => v.lang && v.lang.toLowerCase().startsWith("en"));
  if (en) { u.voice = en; u.lang = en.lang; } else { u.lang = "en-US"; }
  u.rate = 0.95; u.pitch = 1.15;
  speechSynthesis.speak(u);
}

function chime() {
  if (!voiceOn || !ctx) return;
  const t0 = ctx.currentTime;
  [659.25, 783.99, 1046.5].forEach((f, i) => {
    const o = ctx.createOscillator(), g = ctx.createGain();
    o.type = "sine"; o.frequency.value = f;
    g.gain.setValueAtTime(0, t0 + i * 0.18);
    g.gain.linearRampToValueAtTime(0.18, t0 + i * 0.18 + 0.03);
    g.gain.exponentialRampToValueAtTime(0.001, t0 + i * 0.18 + 1.2);
    o.connect(g).connect(ctx.destination);
    o.start(t0 + i * 0.18); o.stop(t0 + i * 0.18 + 1.3);
  });
}

function renderVoiceBtn() {
  const b = $("voice-toggle");
  b.setAttribute("aria-pressed", String(voiceOn));
  b.textContent = voiceOn ? "🔊 Sound" : "🔇 Muted";
}
$("voice-toggle").onclick = (e) => {
  e.stopPropagation();
  voiceOn = !voiceOn;
  try { localStorage.setItem("focus-voice", voiceOn ? "on" : "off"); } catch (err) {}
  if (!voiceOn && "speechSynthesis" in window) speechSynthesis.cancel();
  renderVoiceBtn();
  toast(voiceOn ? "Assistant voice on 🔊" : "Muted 🔇");
};
renderVoiceBtn();

function onCommand(label, result) {
  const t = lastTimer;
  if ((label === "status" || label === "how-much-time") && t) {
    const chips = [["left", t.mode === "stopped" ? "--:--" : t.remaining], ["total focus", t.focus_total], [t.breaks === 1 ? "break" : "breaks", String(t.breaks)]];
    if (t.mode === "stopped") {
      say("The timer isn't running yet", 'Say "focus, start" to begin a session.', chips);
      speak("The timer isn't running. You've studied " + mmssWords(t.focus_total) + " so far.");
    } else {
      say(`${t.remaining} left ⏳`, `Current mode: ${t.label}`, chips);
      speak(`You have ${mmssWords(t.remaining)} left.`);
    }
    return;
  }
  const lines = {
    "start": ["Okay, let's go! 🌿", result],
    "pause": ["Paused for now", result],
    "continue": ["Back at it~", result],
    "break": ["Time for a break ☕", result],
    "take-a-break": ["Time for a break ☕", result],
    "stop": ["Session done, great job! ✨", result],
    "end-session": ["Session done, great job! ✨", result],
    "add-five-minutes": ["5 more minutes ➕", result],
  };
  const [main, sub] = lines[label] || [result, ""];
  say(main, sub);
  const spoken = {
    "start": "Okay, starting now.", "pause": "Okay, paused.", "continue": "Okay, resuming.",
    "break": "Time for a break.", "take-a-break": "Time for a break.",
    "stop": "Session done. Great job!", "end-session": "Session done. Great job!",
    "add-five-minutes": "Okay, five more minutes.",
  };
  if (spoken[label]) speak(spoken[label]);
}

function now() {
  return new Date().toLocaleTimeString("en-GB", { hour12: false });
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

async function api(path, options) {
  const res = await fetch(path, options);
  if (res.status === 401) { location.href = "/login"; throw new Error("Not logged in"); }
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

let study = [];
let statsRange = 7;

async function loadStudy() {
  study = await api("/api/study");
  renderStudy();
}

function fmtMinutes(m) {
  const h = Math.floor(m / 60), r = Math.round(m % 60);
  if (!h) return `${r} min`;
  return r ? `${h} h ${r} min` : `${h} h`;
}

function renderStudy() {
  const total = study.reduce((s, e) => s + e.minutes, 0);
  $("study-total").textContent = fmtMinutes(total);

  const bySubject = {};
  for (const e of study) bySubject[e.subject] = (bySubject[e.subject] || 0) + e.minutes;
  const subjects = Object.entries(bySubject).sort((a, b) => b[1] - a[1]);
  const max = subjects.length ? subjects[0][1] : 1;
  const sbox = $("study-subjects");
  sbox.innerHTML = subjects.length ? "" : '<div class="empty">No entries yet.</div>';
  for (const [name, mins] of subjects) {
    const row = document.createElement("div");
    row.className = "subj";
    row.innerHTML = `<span class="name"></span><span class="b"><div style="width:${(100 * mins / max).toFixed(0)}%"></div></span><span class="m">${fmtMinutes(mins)}</span>`;
    row.querySelector(".name").textContent = name;
    row.title = name;
    sbox.appendChild(row);
  }

  const lbox = $("study-list");
  lbox.innerHTML = study.length ? "" : '<div class="empty">No entries yet.</div>';
  study.forEach((e, i) => {
    const row = document.createElement("div");
    row.className = "line entry";
    const when = new Date(e.time).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
    row.innerHTML = `<span><span class="t">${when}</span><span class="txt"></span></span><button class="x" title="Delete">×</button>`;
    row.querySelector(".txt").textContent = `${e.subject} · ${fmtMinutes(e.minutes)}`;
    row.querySelector(".x").onclick = async () => {
      try {
        await api(`/api/study/${e.id}`, { method: "DELETE" });
        study = study.filter((x) => x.id !== e.id);
        renderStudy();
      } catch (err) { addLog("Failed to delete entry: " + err.message); }
    };
    lbox.prepend(row);
  });
  renderStats();
}

function statsDateKey(date) {
  const d = new Date(date);
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
}

function renderStats() {
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  const start = new Date(today);
  start.setDate(start.getDate() - statsRange + 1);
  const entries = study.filter((e) => new Date(e.time) >= start);
  const total = entries.reduce((sum, e) => sum + Number(e.minutes || 0), 0);
  $("stats-hours").textContent = `${(total / 60).toFixed(1)}h`;

  const byDay = {};
  for (let i = 0; i < statsRange; i++) { const d = new Date(start); d.setDate(start.getDate() + i); byDay[statsDateKey(d)] = 0; }
  entries.forEach((e) => { const key = statsDateKey(e.time); if (key in byDay) byDay[key] += Number(e.minutes || 0); });
  const days = Object.entries(byDay);
  const maxDay = Math.max(1, ...days.map(([, value]) => value));
  const activeDays = days.filter(([, value]) => value > 0);
  const bestDay = days.reduce((best, current) => current[1] > best[1] ? current : best, ["", 0]);
  const average = activeDays.length ? total / activeDays.length : 0;
  $("stats-average").textContent = fmtMinutes(average);
  $("stats-active").textContent = `${activeDays.length} / ${statsRange}`;
  $("stats-best").textContent = bestDay[1] ? fmtMinutes(bestDay[1]) : "—";
  $("stats-best-sub").textContent = bestDay[1] ? new Date(`${bestDay[0]}T12:00:00`).toLocaleDateString("en", { weekday: "long", day: "numeric", month: "short" }) : "No study data yet";
  let streak = 0;
  for (let i = days.length - 1; i >= 0 && days[i][1] > 0; i--) streak++;
  $("stats-streak").textContent = `${streak} day${streak === 1 ? "" : "s"}`;
  $("stats-chart").innerHTML = days.map(([key, value]) => {
    const d = new Date(`${key}T12:00:00`);
    const label = statsRange <= 7 ? d.toLocaleDateString("en", { weekday: "short" }) : `${d.getDate()}/${d.getMonth() + 1}`;
    return `<div class="bar-col" title="${d.toLocaleDateString()} · ${fmtMinutes(value)}"><span class="bar-value">${value ? fmtMinutes(value) : ""}</span><div class="bar" style="height:${Math.max(3, 135 * value / maxDay)}px"></div><span class="bar-label">${label}</span></div>`;
  }).join("");

}

document.querySelectorAll(".stats-filter button").forEach((button) => {
  button.onclick = () => {
    statsRange = Number(button.dataset.range);
    document.querySelectorAll(".stats-filter button").forEach((b) => b.classList.toggle("active", b === button));
    renderStats();
  };
});

function addStudy(entry) {
  if (!entry || !entry.minutes) return;
  study.push(entry);
  renderStudy();
}

$("study-clear").onclick = async () => {
  if (!study.length || !confirm("Delete all study entries?")) return;
  try {
    await api("/api/study", { method: "DELETE" });
    study = [];
    renderStudy();
  } catch (err) { addLog("Failed to delete entry: " + err.message); }
};
renderStudy();

function sourceText(ev) {
  const src = ev.source === "model" ? "own model" : "from transcript";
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
  $("meta").textContent = `Total focus ${t.focus_total} · ${t.breaks} break${t.breaks === 1 ? "" : "s"}`;
  lastTimer = t;

  // ring progress
  if (t.mode !== lastMode && (t.mode === "focus" || t.mode === "break") && lastMode !== "paused") ringTotal = t.remaining_s;
  if (t.remaining_s > ringTotal) ringTotal = t.remaining_s;
  const frac = t.mode === "stopped" || !ringTotal ? 0 : Math.max(0, Math.min(1, t.remaining_s / ringTotal));
  $("ring-prog").style.strokeDashoffset = String(RING_LEN * (1 - frac));

  // mood maskot
  const mood = s.listening ? "ears" : { stopped: "sleepy", focus: "calm", break: "happy", paused: "paused" }[t.mode] || "sleepy";
  $("buddy").dataset.mood = mood;
  if (t.mode !== lastMode && Date.now() > bubbleUntil && IDLE[t.mode]) say(...IDLE[t.mode], [], 0);
  lastMode = t.mode;

  if (!micReady) return;
  if (s.listening) {
    setStatus(`Listening for a command (${s.listen_left.toFixed(1)} s)`, "listen");
  } else {
    setStatus(s.speech ? "Hearing something…" : 'Ready — say "focus"', "on");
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
        addLog(`STUDY LOG: ${msg.study_log.subject || "?"} ${fmtMinutes(msg.study_log.minutes || 0)}`, "from transcript");
        addStudy(msg.study_entry);
      }
      break;
    case "wake":
      addLog('WAKE WORD "focus"', sourceText(msg));
      say("Yes? I'm listening 👂", "Say your command…", [], 6000);
      break;
    case "command":
      addLog(`${NAMES[msg.label] || msg.label} → ${msg.result}`, sourceText(msg));
      onCommand(msg.label, msg.result);
      break;
    case "listen_timeout":
      addLog("No command heard, waiting for \"focus\" again");
      say("Hmm, I didn't catch that…", 'Try again: say "focus" first.', [], 5000);
      break;
    case "timer_done": {
      addLog(msg.text);
      const isBreak = /break/i.test(msg.text);
      say(isBreak ? "Break's over! 🌤️" : "Yay, session done! 🎉",
          isBreak ? 'Ready to go again? Say "focus, start".' : 'Time to rest, say "focus, break".', [], 15000);
      toast(msg.text);
      chime();
      setTimeout(() => speak(isBreak ? "Break is over. Ready to go again?" : "Time is up. Great job, let's take a break."), 700);
      break;
    }
    case "error": addLog("ERROR: " + msg.text); break;
    case "auth_required": location.href = "/login"; break;
  }
}

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => { if (!micReady) setStatus("Setting up the mic…"); sendMode(); };
  ws.onmessage = (e) => onMessage(JSON.parse(e.data));
  ws.onclose = (e) => {
    if (e.code === 4401) { location.href = "/login"; return; }
    setStatus("Disconnected from server, retrying…", "");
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
      setStatus("Click the page to start", "");
    } else {
      setStatus('Ready — say "focus"', "on");
    }
  } catch (err) {
    setStatus("Mic unavailable", "");
    say("I can't hear you 🥺", "Allow microphone access for this site, then reload.", [], 600000);
    $("hint").innerHTML = `<span class="err">Can't access the microphone (${err.name}). Allow microphone access for this site, then reload the page.</span>`;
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
