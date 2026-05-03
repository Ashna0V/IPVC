/* ── State ─────────────────────────────────────────────── */
let camRunning    = false;
let pollTimer     = null;
let currentLesson = null;
let lessons       = [];

const EMO_ICONS = {
  happy: "😊", neutral: "😐", thinking: "🤔",
  focused: "😤", surprised: "😲"
};

function switchTab(name) {
  document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
  ["panelLive","panelLearn","panelRef"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.style.display = "none";
  });
  if (name === "live") {
    document.getElementById("tabLive").classList.add("active");
    document.getElementById("panelLive").style.display = "grid";
  } else if (name === "learn") {
    document.getElementById("tabLearn").classList.add("active");
    document.getElementById("panelLearn").style.display = "block";
    loadLessons();
  } else if (name === "ref") {
    document.getElementById("tabRef").classList.add("active");
    document.getElementById("panelRef").style.display = "block";
    buildAlpha();
  }
}

function toggleCam() { camRunning ? stopCam() : startCam(); }

function startCam() {
  const feed = document.getElementById("feed");
  const ph   = document.getElementById("placeholder");
  const btn  = document.getElementById("btnCam");
  feed.src = "/video_feed?" + Date.now();
  feed.style.display = "block";
  ph.style.display   = "none";
  document.getElementById("badgeGesture").style.display = "block";
  document.getElementById("badgeEmotion").style.display = "block";
  btn.textContent = "⏹ Stop Camera";
  btn.classList.add("danger");
  document.getElementById("dotLive").classList.add("live");
  document.getElementById("lblLive").textContent = "LIVE";
  camRunning = true;
  pollTimer  = setInterval(pollState, 200);
}

function stopCam() {
  fetch("/api/stop", { method: "POST" });
  const feed = document.getElementById("feed");
  feed.src = "";
  feed.style.display = "none";
  document.getElementById("placeholder").style.display = "flex";
  document.getElementById("badgeGesture").style.display = "none";
  document.getElementById("badgeEmotion").style.display = "none";
  const btn = document.getElementById("btnCam");
  btn.textContent = "▶ Start Camera";
  btn.classList.remove("danger");
  document.getElementById("dotLive").classList.remove("live");
  document.getElementById("lblLive").textContent = "OFFLINE";
  camRunning = false;
  clearInterval(pollTimer);
}

async function pollState() {
  try {
    const data = await fetch("/api/state").then(r => r.json());
    updateUI(data);
  } catch (_) {}
}

function updateUI(d) {
  const g   = d.gesture || "–";
  const pct = Math.round((d.conf || 0) * 100);
  document.getElementById("badgeLetter").textContent   = g;
  document.getElementById("confFill").style.width      = pct + "%";
  document.getElementById("confPct").textContent       = pct + " %";
  document.getElementById("statSign").textContent      = g;
  document.getElementById("statConf").textContent      = pct + " %";
  const sent = d.sentence || "";
  document.getElementById("sentenceText").innerHTML    = sent + "<span class=\"cursor\"></span>";
  const emo  = d.emotion || "neutral";
  const icon = EMO_ICONS[emo] || "😐";
  document.getElementById("emoOverlayIcon").textContent = icon;
  document.getElementById("emoOverlayText").textContent = emo;
  document.getElementById("emoIcon").textContent        = icon;
  document.getElementById("emoText").textContent        = emo;
  const fd = document.getElementById("dotFace");
  fd.style.background = d.face ? "var(--blue)" : "var(--dim)";
  document.getElementById("lblFace").textContent = d.face ? "FACE ✓" : "NO FACE";
  if (currentLesson) {
    const rv = document.getElementById("resultVal");
    rv.textContent = d.gesture || "—";
    rv.className   = "result-val" + (d.gesture === currentLesson.letter ? " ok" : "");
  }
}

function sendSigned() {
  const txt = document.getElementById("sentenceText").textContent.replace(/\s*$/, "").trim();
  if (!txt) return;
  pushBubble(txt, "signed");
  fetch("/api/send", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: txt })
  });
}

function sendTyped() {
  const inp = document.getElementById("chatInput");
  const txt = inp.value.trim();
  if (!txt) return;
  pushBubble(txt, "signed");
  inp.value = "";
}

function pushBubble(text, type) {
  const feed = document.getElementById("chatFeed");
  const time = new Date().toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit" });
  const div  = document.createElement("div");
  div.className = "bubble " + type;
  div.innerHTML = (type === "signed" ? "🤟 " : "") + text + "<div class=\"btime\">" + time + "</div>";
  feed.appendChild(div);
  feed.scrollTop = feed.scrollHeight;
  const n = feed.querySelectorAll(".bubble.signed").length;
  document.getElementById("msgCnt").textContent = n + " msg" + (n !== 1 ? "s" : "");
}

function clearAll() {
  fetch("/api/clear", { method: "POST" });
  document.getElementById("sentenceText").innerHTML = "<span class=\"cursor\"></span>";
  document.getElementById("translated").textContent = "—";
}

async function translateNow() {
  const text = document.getElementById("sentenceText").textContent.trim();
  const lang = document.getElementById("langSel").value;
  if (!text) { toast("Nothing to translate!"); return; }
  const data = await fetch("/api/translate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, language: lang })
  }).then(r => r.json());
  document.getElementById("translated").textContent = data.translated;
  toast("Translated to " + lang + "!");
}

function speakText() {
  const text = document.getElementById("sentenceText").textContent.trim();
  if (!text) { toast("Nothing to speak!"); return; }
  if (!("speechSynthesis" in window)) { toast("Speech not supported"); return; }
  const u = new SpeechSynthesisUtterance(text);
  u.rate  = 0.9; u.pitch = 1.0;
  speechSynthesis.speak(u);
  toast("🔊 Speaking: " + text.slice(0, 30));
}

async function loadLessons() {
  if (lessons.length) return;
  const data = await fetch("/api/lessons").then(r => r.json());
  lessons    = data.lessons;
  const grid = document.getElementById("lessonGrid");
  grid.innerHTML = "";
  lessons.forEach(lesson => {
    const card = document.createElement("div");
    card.className = "lesson-card";
    card.id        = "lc-" + lesson.letter;
    card.onclick   = () => selectLesson(lesson);
    card.innerHTML = "<div class=\"lc-emoji\">" + lesson.emoji + "</div><div class=\"lc-letter\">" + lesson.letter + "</div><div class=\"lc-desc\">" + lesson.instruction + "</div>";
    grid.appendChild(card);
  });
}

function selectLesson(lesson) {
  currentLesson = lesson;
  document.querySelectorAll(".lesson-card").forEach(c => c.classList.remove("active-l"));
  document.getElementById("lc-" + lesson.letter).classList.add("active-l");
  document.getElementById("targetEmoji").textContent  = lesson.emoji;
  document.getElementById("targetLetter").textContent = lesson.letter;
  document.getElementById("targetInstr").textContent  = lesson.instruction;
  document.getElementById("practiceArea").style.display = "flex";
  document.getElementById("resultVal").textContent = "—";
  document.getElementById("resultVal").className   = "result-val";
  document.getElementById("feedback").textContent  = "";
  document.getElementById("feedback").className    = "feedback";
}

async function checkGesture() {
  if (!currentLesson) { toast("Select a letter first!"); return; }
  const data = await fetch("/api/check", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target: currentLesson.letter })
  }).then(r => r.json());
  const rv = document.getElementById("resultVal");
  const fb = document.getElementById("feedback");
  rv.textContent = data.detected || "—";
  if (data.correct) {
    rv.className = "result-val ok";
    fb.textContent = "✓ Perfect! Great job!";
    fb.className = "feedback ok";
    document.getElementById("lc-" + currentLesson.letter).classList.add("done");
    toast("🎉 Correct!");
  } else {
    rv.className = "result-val fail";
    fb.textContent = "✗ Keep trying! Showing: " + (data.detected || "nothing detected");
    fb.className = "feedback fail";
  }
  const s   = data.stats;
  const acc = s.total > 0 ? Math.round(s.correct / s.total * 100) : 0;
  document.getElementById("badgeAcc").textContent    = "Accuracy: " + acc + " %";
  document.getElementById("badgeStreak").textContent = "🔥 Streak: " + s.streak;
  const prog = lessons.length > 0 ? Math.round(s.learned.length / lessons.length * 100) : 0;
  document.getElementById("progressFill").style.width = prog + "%";
}

function nextLesson() {
  if (!currentLesson || !lessons.length) return;
  const idx  = lessons.findIndex(l => l.letter === currentLesson.letter);
  const next = lessons[(idx + 1) % lessons.length];
  selectLesson(next);
}

function buildAlpha() {
  const grid = document.getElementById("alphaGrid");
  if (grid.children.length > 0) return;
  const ASL = [
    {l:"A",e:"✊",h:"Fist"},{l:"B",e:"🖐️",h:"4 up"},{l:"C",e:"🤏",h:"C curve"},
    {l:"D",e:"☝️",h:"Index up"},{l:"E",e:"✋",h:"All curled"},{l:"F",e:"👌",h:"OK-ish"},
    {l:"G",e:"👉",h:"Point side"},{l:"H",e:"✌️",h:"2 sideways"},{l:"I",e:"🤙",h:"Pinky up"},
    {l:"J",e:"🤙",h:"J motion"},{l:"K",e:"✌️",h:"K shape"},{l:"L",e:"👆",h:"L shape"},
    {l:"M",e:"✊",h:"3 on thumb"},{l:"N",e:"✊",h:"2 on thumb"},{l:"O",e:"👌",h:"O circle"},
    {l:"P",e:"👇",h:"P down"},{l:"Q",e:"👇",h:"Q down"},{l:"R",e:"✌️",h:"Crossed"},
    {l:"S",e:"✊",h:"S fist"},{l:"T",e:"✊",h:"Thumb in"},{l:"U",e:"✌️",h:"2 together"},
    {l:"V",e:"✌️",h:"Peace"},{l:"W",e:"🖖",h:"3 up"},{l:"X",e:"☝️",h:"Hook"},
    {l:"Y",e:"🤙",h:"Y shape"},{l:"Z",e:"☝️",h:"Z trace"},
  ];
  ASL.forEach(a => {
    const c = document.createElement("div");
    c.className = "alpha-card";
    c.innerHTML = "<div class=\"alpha-emoji\">" + a.e + "</div><div class=\"alpha-letter\">" + a.l + "</div><div class=\"alpha-hint\">" + a.h + "</div>";
    grid.appendChild(c);
  });
  const COMMON = [
    {icon:"👍",label:"GOOD / YES",desc:"Thumb pointing up"},
    {icon:"👎",label:"NO / BAD",desc:"Thumb pointing down"},
    {icon:"✌️",label:"V / PEACE / 2",desc:"Index + middle up"},
    {icon:"🤙",label:"Y / CALL ME",desc:"Thumb + pinky out"},
    {icon:"☝️",label:"D / ONE / POINT",desc:"Only index finger up"},
    {icon:"✊",label:"A / FIST",desc:"Closed fist, thumb side"},
    {icon:"🖐️",label:"B / FIVE / OPEN",desc:"All fingers extended"},
    {icon:"🤏",label:"C / CURVE",desc:"Hand in C shape"},
  ];
  const cg = document.getElementById("commonGrid");
  COMMON.forEach(s => {
    const c = document.createElement("div");
    c.className = "common-card";
    c.innerHTML = "<div class=\"cc-icon\">" + s.icon + "</div><div class=\"cc-label\">" + s.label + "</div><div class=\"cc-desc\">" + s.desc + "</div>";
    cg.appendChild(c);
  });
}

let toastTimer = null;
function toast(msg) {
  const el = document.getElementById("toast");
  el.textContent   = msg;
  el.style.display = "block";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.style.display = "none"; }, 2400);
}

window.addEventListener("beforeunload", () => {
  if (camRunning) fetch("/api/stop", { method: "POST" });
});
