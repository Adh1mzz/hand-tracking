// ==========================================
// 1. KONFIGURASI AUDIO SYNC & RECORDING
// ==========================================
const AUDIO_FILE = "lagu.mp3";

const AUDIO_TIMESTAMPS = {
  "EXTREME THUNDERSTORM": 0.0,
  "FLYING LOVE": 6.0,
  "CYBERPUNK LASER CLUB": 12.0,
};

const AUTO_RECORD_ON_START = true;
const RECORD_FPS = 30;
const GESTURE_HOLD_MS = 250;

// Fallback koneksi 21 landmark tangan MediaPipe jika CDN tidak mengekspor HAND_CONNECTIONS
const FALLBACK_HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

// ==========================================
// 2. ELEMEN DOM & STATE APLIKASI
// ==========================================
const videoEl = document.getElementById("webcam");
const canvas = document.getElementById("output-canvas");
const ctx = canvas.getContext("2d", { alpha: false });

const startOverlay = document.getElementById("start-overlay");
const startBtn = document.getElementById("start-btn");
const startStatus = document.getElementById("start-status");
const hudBottom = document.getElementById("hud-bottom");

const fpsBadge = document.getElementById("fps-badge");
const audioBadge = document.getElementById("audio-badge");
const filterBadge = document.getElementById("filter-badge");
const recPill = document.getElementById("rec-pill");
const recTimerEl = document.getElementById("rec-timer");

const recBtn = document.getElementById("rec-btn");
const recBtnLabel = document.getElementById("rec-btn-label");
const mirrorBtn = document.getElementById("mirror-btn");
const flipCamBtn = document.getElementById("flip-cam-btn");
const muteBtn = document.getElementById("mute-btn");
const downloadLink = document.getElementById("download-link");
const toastEl = document.getElementById("toast");

let handsInstance = null;
let cameraStream = null;
let isDetecting = false;
let isRunning = false;
let mirrorMode = true;
let facingMode = "user";
let latestLandmarks = [];

// Timing & FPS
let lastFrameTime = performance.now();
let fpsSmooth = 60;
let lastHudTime = 0;

// Partikel efek visual
const rainDrops = [];
const flyingHearts = [];
const eqLevels = new Array(18).fill(28);
let screenFlashAlpha = 0;
let lastAudioFilter = "NONE";

// ==========================================
// 3. WEB AUDIO API (SYNC + STREAM KE RECORDER)
// ==========================================
let audioCtx = null;
let audioBuffer = null;
let activeSource = null;
let speakerGain = null;
let analyserNode = null;
let freqData = null;
let mediaStreamDest = null;
let isMuted = false;

async function initAudioEngine() {
  if (!audioCtx) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AudioCtx();
    analyserNode = audioCtx.createAnalyser();
    analyserNode.fftSize = 64;
    freqData = new Uint8Array(analyserNode.frequencyBinCount);

    speakerGain = audioCtx.createGain();
    speakerGain.gain.value = isMuted ? 0 : 1;

    mediaStreamDest = audioCtx.createMediaStreamDestination();

    // Sinyal senyap 0-gain menjaga track audio MediaStream selalu aktif dari t=0
    const keepAliveOsc = audioCtx.createOscillator();
    const keepAliveGain = audioCtx.createGain();
    keepAliveGain.gain.value = 0;
    keepAliveOsc.connect(keepAliveGain);
    keepAliveGain.connect(mediaStreamDest);
    keepAliveOsc.start();

    analyserNode.connect(speakerGain);
    speakerGain.connect(audioCtx.destination);
    analyserNode.connect(mediaStreamDest);
  }

  if (audioCtx.state === "suspended") {
    await audioCtx.resume();
  }

  if (audioBuffer) return;

  try {
    const res = await fetch(AUDIO_FILE);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const arrayBuf = await res.arrayBuffer();
    audioBuffer = await audioCtx.decodeAudioData(arrayBuf);
    audioBadge.textContent = "Audio: Ready";
  } catch (err) {
    console.warn("[Audio] lagu.mp3 tidak ditemukan atau gagal dimuat:", err);
    audioBadge.textContent = "Audio: No File";
  }
}

function playFilterAudio(filterName) {
  if (!audioCtx || !audioBuffer || !analyserNode) return;

  if (activeSource) {
    try {
      activeSource.stop();
      activeSource.disconnect();
    } catch (_) {
      // Abaikan jika source sudah berhenti
    }
    activeSource = null;
  }

  if (!(filterName in AUDIO_TIMESTAMPS)) {
    return;
  }

  const startOffset = AUDIO_TIMESTAMPS[filterName] % Math.max(audioBuffer.duration, 0.01);
  const src = audioCtx.createBufferSource();
  src.buffer = audioBuffer;
  src.loop = true;
  src.connect(analyserNode);
  src.start(0, startOffset);
  activeSource = src;
}

// ==========================================
// 4. AUTO-RECORDER (CANVAS + WEB AUDIO -> MP4 / WEBM)
// ==========================================
let mediaRecorder = null;
let recordedChunks = [];
let recStartTime = 0;
let isRecording = false;
let lastBlobUrl = null;
let currentMimeType = "";

function pickRecorderMimeType() {
  const candidates = [
    "video/mp4;codecs=avc1.42E01E,mp4a.40.2",
    "video/mp4;codecs=avc1,mp4a.40.2",
    "video/mp4;codecs=h264,aac",
    "video/mp4",
    "video/webm;codecs=vp9,opus",
    "video/webm;codecs=vp8,opus",
    "video/webm",
  ];
  for (const mime of candidates) {
    if (typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported(mime)) {
      return mime;
    }
  }
  return "";
}

function getFileExtension(mime) {
  return mime.includes("mp4") ? "mp4" : "webm";
}

function formatTimestampName() {
  const d = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
}

function startRecording() {
  if (isRecording || typeof MediaRecorder === "undefined") return;

  const canvasStream = canvas.captureStream(RECORD_FPS);
  const tracks = [...canvasStream.getVideoTracks()];
  if (mediaStreamDest) {
    tracks.push(...mediaStreamDest.stream.getAudioTracks());
  }
  const combinedStream = new MediaStream(tracks);

  currentMimeType = pickRecorderMimeType();
  const options = currentMimeType
    ? { mimeType: currentMimeType, videoBitsPerSecond: 4_000_000 }
    : { videoBitsPerSecond: 4_000_000 };

  try {
    mediaRecorder = new MediaRecorder(combinedStream, options);
  } catch (err) {
    console.warn("[Recorder] Fallback default MediaRecorder:", err);
    mediaRecorder = new MediaRecorder(combinedStream);
    currentMimeType = mediaRecorder.mimeType || "video/webm";
  }

  recordedChunks = [];
  mediaRecorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) {
      recordedChunks.push(e.data);
    }
  };

  mediaRecorder.onstop = () => {
    const finalMime = currentMimeType || mediaRecorder.mimeType || "video/webm";
    const ext = getFileExtension(finalMime);
    const blob = new Blob(recordedChunks, { type: finalMime });

    if (lastBlobUrl) URL.revokeObjectURL(lastBlobUrl);
    lastBlobUrl = URL.createObjectURL(blob);

    const filename = `hand_filter_${formatTimestampName()}.${ext}`;
    downloadLink.href = lastBlobUrl;
    downloadLink.download = filename;
    downloadLink.classList.remove("hidden");
    downloadLink.click();

    showToast(`Video tersimpan: ${filename} (${ext.toUpperCase()})`);
  };

  mediaRecorder.start(500);
  isRecording = true;
  recStartTime = performance.now();
  recPill.classList.remove("hidden");
  recBtn.classList.add("active");
  recBtnLabel.textContent = "Stop & Simpan";
}

function stopRecording() {
  if (!isRecording || !mediaRecorder) return;
  isRecording = false;
  recPill.classList.add("hidden");
  recBtn.classList.remove("active");
  recBtnLabel.textContent = "Mulai Rekam";
  if (mediaRecorder.state !== "inactive") {
    mediaRecorder.stop();
  }
}

function toggleRecording() {
  if (isRecording) {
    stopRecording();
  } else {
    startRecording();
  }
}

// ==========================================
// 5. DETEKSI GESTUR TANGAN + STABILIZER
// ==========================================
function dist2D(p1, p2) {
  return Math.hypot(p1.x - p2.x, p1.y - p2.y);
}

function getPalmSize(lm) {
  return Math.max(dist2D(lm[0], lm[9]), 1e-5);
}

function isFingerExtended(lm, tipIdx, palm) {
  const pipIdx = tipIdx - 2;
  const mcpIdx = tipIdx - 3;
  return (
    dist2D(lm[tipIdx], lm[0]) > dist2D(lm[pipIdx], lm[0]) * 1.12 &&
    dist2D(lm[tipIdx], lm[mcpIdx]) > palm * 0.5
  );
}

function isFingerFolded(lm, tipIdx, palm) {
  const pipIdx = tipIdx - 2;
  const mcpIdx = tipIdx - 3;
  return (
    dist2D(lm[tipIdx], lm[0]) < dist2D(lm[pipIdx], lm[0]) * 1.08 ||
    dist2D(lm[tipIdx], lm[mcpIdx]) < palm * 0.5 ||
    lm[tipIdx].y > lm[pipIdx].y
  );
}

function isThumbsDown(lm) {
  const palm = getPalmSize(lm);
  const thumbExtended =
    dist2D(lm[4], lm[5]) > palm * 0.45 && dist2D(lm[4], lm[0]) > dist2D(lm[3], lm[0]);
  const dy = lm[4].y - lm[2].y;
  const dx = Math.abs(lm[4].x - lm[2].x);
  const thumbDown = lm[4].y > lm[3].y && lm[3].y > lm[2].y && dy > palm * 0.38 && dy > dx * 0.7;
  const fingersFolded = [8, 12, 16, 20].every((tip) => isFingerFolded(lm, tip, palm));
  return thumbExtended && thumbDown && fingersFolded;
}

function isMetalSign(lm) {
  const palm = getPalmSize(lm);
  const indexUp = lm[8].y < lm[6].y && isFingerExtended(lm, 8, palm);
  const pinkyUp = lm[20].y < lm[18].y && isFingerExtended(lm, 20, palm);
  const middleDown = lm[12].y > lm[10].y && isFingerFolded(lm, 12, palm);
  const ringDown = lm[16].y > lm[14].y && isFingerFolded(lm, 16, palm);
  return indexUp && pinkyUp && middleDown && ringDown;
}

function detectHeartGesture(l1, l2, w, h) {
  const avgPalm = (getPalmSize(l1) + getPalmSize(l2)) * 0.5;
  const thresh = Math.max(0.08, avgPalm * 0.65);
  const indexClose = dist2D(l1[8], l2[8]) < thresh;
  const thumbClose = dist2D(l1[4], l2[4]) < thresh;
  const topY = (l1[8].y + l2[8].y) * 0.5;
  const bottomY = (l1[4].y + l2[4].y) * 0.5;

  if (indexClose && thumbClose && topY < bottomY) {
    const normX = (l1[8].x + l2[8].x + l1[4].x + l2[4].x) * 0.25;
    const normY = (l1[8].y + l2[8].y + l1[4].y + l2[4].y) * 0.25;
    const cx = (mirrorMode ? 1 - normX : normX) * w;
    const cy = normY * h;
    return { matched: true, cx, cy };
  }
  return { matched: false, cx: w * 0.5, cy: h * 0.5 };
}

function detectGesture(landmarksList, w, h) {
  if (!landmarksList || landmarksList.length === 0) {
    return { filter: "NONE", loveCenter: { x: w * 0.5, y: h * 0.5 } };
  }

  if (landmarksList.length === 2) {
    const heart = detectHeartGesture(landmarksList[0], landmarksList[1], w, h);
    if (heart.matched) {
      return { filter: "FLYING LOVE", loveCenter: { x: heart.cx, y: heart.cy } };
    }
  }

  if (landmarksList.some((lm) => isThumbsDown(lm))) {
    return { filter: "EXTREME THUNDERSTORM", loveCenter: { x: w * 0.5, y: h * 0.5 } };
  }

  if (landmarksList.some((lm) => isMetalSign(lm))) {
    return { filter: "CYBERPUNK LASER CLUB", loveCenter: { x: w * 0.5, y: h * 0.5 } };
  }

  return { filter: "NONE", loveCenter: { x: w * 0.5, y: h * 0.5 } };
}

class GestureStabilizer {
  constructor(holdMs = GESTURE_HOLD_MS, confirmFrames = 2) {
    this.holdMs = holdMs;
    this.confirmFrames = confirmFrames;
    this.current = "NONE";
    this.candidate = "NONE";
    this.candidateCount = 0;
    this.lastActiveTime = 0;
  }

  update(rawGesture, now) {
    if (rawGesture !== "NONE") {
      this.lastActiveTime = now;
      if (rawGesture === this.current) {
        this.candidate = rawGesture;
        this.candidateCount = 0;
        return this.current;
      }
      if (rawGesture === this.candidate) {
        this.candidateCount += 1;
      } else {
        this.candidate = rawGesture;
        this.candidateCount = 1;
      }
      if (this.candidateCount >= this.confirmFrames) {
        this.current = rawGesture;
        this.candidateCount = 0;
      }
      return this.current;
    }

    if (this.current !== "NONE" && now - this.lastActiveTime <= this.holdMs) {
      return this.current;
    }

    this.current = "NONE";
    this.candidate = "NONE";
    this.candidateCount = 0;
    return this.current;
  }
}

const stabilizer = new GestureStabilizer();

// ==========================================
// 6. RENDERING EFEK VISUAL CANVAS 2D (60 FPS)
// ==========================================
function drawHandWireframe(landmarksList, w, h, color) {
  const connections = window.HAND_CONNECTIONS || FALLBACK_HAND_CONNECTIONS;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 2.5;
  ctx.shadowColor = color;
  ctx.shadowBlur = 10;

  for (const lm of landmarksList) {
    ctx.beginPath();
    for (const [startIdx, endIdx] of connections) {
      const p1 = lm[startIdx];
      const p2 = lm[endIdx];
      const x1 = (mirrorMode ? 1 - p1.x : p1.x) * w;
      const y1 = p1.y * h;
      const x2 = (mirrorMode ? 1 - p2.x : p2.x) * w;
      const y2 = p2.y * h;
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
    }
    ctx.stroke();

    for (const pt of lm) {
      const x = (mirrorMode ? 1 - pt.x : pt.x) * w;
      const y = pt.y * h;
      ctx.beginPath();
      ctx.arc(x, y, 3.2, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.restore();
}

function drawLightningBolt(startX, startY, endY, width, depth = 0) {
  let currX = startX;
  let currY = startY;
  const segments = [];

  while (currY < endY) {
    const stepY = 20 + Math.random() * 28;
    const stepX = (Math.random() - 0.5) * 68;
    const nextX = currX + stepX;
    const nextY = Math.min(currY + stepY, endY);
    segments.push([currX, currY, nextX, nextY]);

    if (depth < 2 && Math.random() < 0.28) {
      const branchEnd = Math.min(endY, nextY + 80 + Math.random() * 140);
      drawLightningBolt(nextX, nextY, branchEnd, Math.max(1.2, width * 0.62), depth + 1);
    }
    currX = nextX;
    currY = nextY;
  }

  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  // Layer neon glow biru cyan
  ctx.beginPath();
  for (const [x1, y1, x2, y2] of segments) {
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
  }
  ctx.strokeStyle = "rgba(45, 226, 255, 0.95)";
  ctx.shadowColor = "#00e5ff";
  ctx.shadowBlur = 22;
  ctx.lineWidth = width + 4;
  ctx.stroke();

  // Inti putih menyilaukan
  ctx.shadowBlur = 6;
  ctx.shadowColor = "#ffffff";
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = Math.max(1, width * 0.48);
  ctx.stroke();
  ctx.restore();
}

function applyThunderstorm(w, h, dt) {
  if (rainDrops.length === 0) {
    for (let i = 0; i < 120; i += 1) {
      rainDrops.push({
        x: Math.random() * (w + 150),
        y: Math.random() * h,
        speed: 950 + Math.random() * 650,
        len: 18 + Math.random() * 14,
      });
    }
  }

  // Tint biru dingin gelap
  ctx.fillStyle = "rgba(15, 50, 140, 0.28)";
  ctx.fillRect(0, 0, w, h);

  // Hujan miring cepat
  ctx.save();
  ctx.strokeStyle = "rgba(215, 238, 255, 0.72)";
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  for (const drop of rainDrops) {
    ctx.moveTo(drop.x, drop.y);
    ctx.lineTo(drop.x - 6, drop.y + drop.len);
    drop.x -= 240 * dt;
    drop.y += drop.speed * dt;
    if (drop.y > h || drop.x < -20) {
      drop.x = Math.random() * (w + 180);
      drop.y = -30 - Math.random() * 60;
    }
  }
  ctx.stroke();
  ctx.restore();

  // Petir bercabang rekursif & screen flash acak
  if (Math.random() < 0.085) {
    screenFlashAlpha = 0.28;
    const startX = w * (0.15 + Math.random() * 0.7);
    const endY = h * (0.65 + Math.random() * 0.3);
    drawLightningBolt(startX, 0, endY, 3.6, 0);
  }

  if (screenFlashAlpha > 0.01) {
    ctx.fillStyle = `rgba(225, 245, 255, ${screenFlashAlpha.toFixed(3)})`;
    ctx.fillRect(0, 0, w, h);
    screenFlashAlpha *= Math.pow(0.08, dt);
  }
}

function drawParametricNeonHeart(cx, cy, scale, glowColor) {
  const steps = 36;
  ctx.save();
  ctx.beginPath();
  for (let i = 0; i <= steps; i += 1) {
    const t = (i / steps) * Math.PI * 2;
    const x = 16 * Math.pow(Math.sin(t), 3);
    const y = -(13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t));
    const px = cx + x * scale;
    const py = cy + y * scale;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();

  // Outer glow pink/ungu
  ctx.strokeStyle = glowColor;
  ctx.shadowColor = glowColor;
  ctx.shadowBlur = 18;
  ctx.lineWidth = 4.5;
  ctx.stroke();

  // Inti putih terang
  ctx.shadowBlur = 4;
  ctx.shadowColor = "#ffffff";
  ctx.strokeStyle = "#ffe6ff";
  ctx.lineWidth = 1.6;
  ctx.stroke();
  ctx.restore();
}

function applyFlyingLove(w, h, center, dt) {
  ctx.fillStyle = "rgba(180, 35, 165, 0.22)";
  ctx.fillRect(0, 0, w, h);

  const neonColors = ["#ff32dc", "#d52bff", "#ff64b4", "#ff4ecd"];
  if (flyingHearts.length < 34 && Math.random() < 0.45) {
    flyingHearts.push({
      x: center.x + (Math.random() - 0.5) * 90,
      y: center.y + (Math.random() - 0.5) * 35,
      speed: 140 + Math.random() * 190,
      scale: 0.75 + Math.random() * 1.1,
      phase: Math.random() * Math.PI * 2,
      color: neonColors[Math.floor(Math.random() * neonColors.length)],
    });
  }

  for (let i = flyingHearts.length - 1; i >= 0; i -= 1) {
    const heart = flyingHearts[i];
    drawParametricNeonHeart(heart.x, heart.y, heart.scale, heart.color);
    heart.y -= heart.speed * dt;
    heart.x += Math.sin(heart.y * 0.035 + heart.phase) * 95 * dt;
    if (heart.y < -50) {
      flyingHearts.splice(i, 1);
    }
  }
}

function applyCyberpunkClub(w, h, dt, now) {
  const cx = w * 0.5;
  const cy = 48;
  const colors = ["#ff00ff", "#00ffff", "#00ff64", "#ff6400"];

  // Laser beams memancar dinamis dari bola disko
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  for (let i = 0; i < 8; i += 1) {
    const col = colors[i % colors.length];
    const sweep = Math.sin(now * 0.0032 + i * 0.9) * 0.45 + 0.5;
    const jitter = (Math.random() - 0.5) * w * 0.14;
    const endX = sweep * w + jitter;
    const endY = h * (0.58 + (i % 3) * 0.14);

    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(endX, endY);
    ctx.strokeStyle = col;
    ctx.shadowColor = col;
    ctx.shadowBlur = 18;
    ctx.lineWidth = 4;
    ctx.stroke();

    ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
    ctx.shadowBlur = 0;
    ctx.lineWidth = 1.2;
    ctx.stroke();
  }

  // Equalizer bars ritmis di bagian bawah
  if (analyserNode && freqData) {
    analyserNode.getByteFrequencyData(freqData);
  }
  const numBars = eqLevels.length;
  const barW = w / numBars;
  for (let i = 0; i < numBars; i += 1) {
    const audioEnergy = freqData ? freqData[i % freqData.length] / 255 : 0;
    const beatWave = (Math.sin(now * 0.012 + i * 0.65) * 0.5 + 0.5) * 70;
    const targetH = 26 + audioEnergy * 135 + beatWave;
    eqLevels[i] += (targetH - eqLevels[i]) * Math.min(1, dt * 14);

    const col = colors[i % colors.length];
    const bx = i * barW + 5;
    const bw = Math.max(4, barW - 10);
    const bh = eqLevels[i];
    ctx.fillStyle = col;
    ctx.shadowColor = col;
    ctx.shadowBlur = 14;
    ctx.fillRect(bx, h - bh, bw, bh);
  }
  ctx.restore();

  // Bola disko di tengah atas layar
  ctx.save();
  const grad = ctx.createRadialGradient(cx - 8, cy - 8, 4, cx, cy, 28);
  grad.addColorStop(0, "#ffffff");
  grad.addColorStop(0.55, "#cfd9ff");
  grad.addColorStop(1, "#556488");
  ctx.fillStyle = grad;
  ctx.shadowColor = "#00ffff";
  ctx.shadowBlur = 24;
  ctx.beginPath();
  ctx.arc(cx, cy, 28, 0, Math.PI * 2);
  ctx.fill();

  // Grid pantulan bola disko
  ctx.strokeStyle = "rgba(255, 255, 255, 0.45)";
  ctx.lineWidth = 1;
  ctx.shadowBlur = 0;
  ctx.beginPath();
  ctx.arc(cx, cy, 28, 0, Math.PI * 2);
  ctx.moveTo(cx - 28, cy);
  ctx.lineTo(cx + 28, cy);
  ctx.moveTo(cx, cy - 28);
  ctx.lineTo(cx, cy + 28);
  ctx.stroke();
  ctx.restore();
}

// ==========================================
// 7. MEDIAPIPE HANDS & LOOP 60 FPS
// ==========================================
function initMediaPipeHands() {
  if (typeof window.Hands !== "function") {
    throw new Error("Library @mediapipe/hands gagal dimuat dari CDN.");
  }
  const hands = new window.Hands({
    locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`,
  });
  hands.setOptions({
    maxNumHands: 2,
    modelComplexity: 1,
    minDetectionConfidence: 0.65,
    minTrackingConfidence: 0.65,
  });
  hands.onResults((results) => {
    latestLandmarks = results.multiHandLandmarks || [];
  });
  return hands;
}

async function startCamera(mode) {
  if (cameraStream) {
    cameraStream.getTracks().forEach((t) => t.stop());
    cameraStream = null;
  }

  const stream = await navigator.mediaDevices.getUserMedia({
    video: {
      facingMode: { ideal: mode },
      width: { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: 30 },
    },
    audio: false,
  });

  cameraStream = stream;
  videoEl.srcObject = stream;
  await videoEl.play();

  if (!isRecording) {
    canvas.width = videoEl.videoWidth || 1280;
    canvas.height = videoEl.videoHeight || 720;
  }
}

async function triggerHandDetection() {
  if (isDetecting || !handsInstance || videoEl.readyState < 2) return;
  isDetecting = true;
  try {
    await handsInstance.send({ image: videoEl });
  } catch (err) {
    console.warn("[MediaPipe] Deteksi frame dilewati:", err);
  } finally {
    isDetecting = false;
  }
}

function updateHud(now, activeFilter) {
  if (now - lastHudTime < 120) return;
  lastHudTime = now;

  fpsBadge.textContent = `FPS: ${Math.round(fpsSmooth)}`;

  if (activeFilter === "NONE") {
    filterBadge.classList.add("hidden");
  } else {
    filterBadge.textContent = activeFilter;
    filterBadge.classList.remove("hidden", "thunder", "cyberpunk");
    if (activeFilter === "EXTREME THUNDERSTORM") filterBadge.classList.add("thunder");
    else if (activeFilter === "CYBERPUNK LASER CLUB") filterBadge.classList.add("cyberpunk");
  }

  if (isRecording) {
    const sec = Math.floor((now - recStartTime) / 1000);
    const mm = String(Math.floor(sec / 60)).padStart(2, "0");
    const ss = String(sec % 60).padStart(2, "0");
    recTimerEl.textContent = `REC ${mm}:${ss}`;
  }
}

function renderFrame(now) {
  if (!isRunning) return;

  const dt = Math.min(0.05, Math.max(0.001, (now - lastFrameTime) / 1000));
  const instFps = 1 / dt;
  fpsSmooth = fpsSmooth * 0.88 + instFps * 0.12;
  lastFrameTime = now;

  const w = canvas.width;
  const h = canvas.height;

  // 1. Gambar frame webcam ke Canvas 2D (mendukung mirror mode)
  if (videoEl.readyState >= 2) {
    if (
      !isRecording &&
      videoEl.videoWidth &&
      (canvas.width !== videoEl.videoWidth || canvas.height !== videoEl.videoHeight)
    ) {
      canvas.width = videoEl.videoWidth;
      canvas.height = videoEl.videoHeight;
    }

    ctx.save();
    if (mirrorMode) {
      ctx.translate(canvas.width, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);
    ctx.restore();

    // Kirim frame ke MediaPipe secara non-blocking
    triggerHandDetection();
  } else {
    ctx.fillStyle = "#070913";
    ctx.fillRect(0, 0, w, h);
  }

  // 2. Deteksi gestur & stabilisasi
  const { filter: rawFilter, loveCenter } = detectGesture(latestLandmarks, canvas.width, canvas.height);
  const activeFilter = stabilizer.update(rawFilter, now);

  // 3. Sinkronisasi audio lagu.mp3
  if (activeFilter !== lastAudioFilter) {
    playFilterAudio(activeFilter);
    lastAudioFilter = activeFilter;
  }

  // 4. Gambar wireframe tangan dengan warna dinamis
  if (latestLandmarks.length > 0) {
    let wireColor = "#00f0ff";
    if (activeFilter === "EXTREME THUNDERSTORM") wireColor = "#32c8ff";
    else if (activeFilter === "FLYING LOVE") wireColor = "#ff64ff";
    else if (activeFilter === "CYBERPUNK LASER CLUB") wireColor = "#00ff64";
    drawHandWireframe(latestLandmarks, canvas.width, canvas.height, wireColor);
  }

  // 5. Terapkan efek visual filter aktif
  if (activeFilter === "EXTREME THUNDERSTORM") {
    applyThunderstorm(canvas.width, canvas.height, dt);
  } else if (activeFilter === "FLYING LOVE") {
    applyFlyingLove(canvas.width, canvas.height, loveCenter, dt);
  } else if (activeFilter === "CYBERPUNK LASER CLUB") {
    applyCyberpunkClub(canvas.width, canvas.height, dt, now);
  } else {
    flyingHearts.length = 0;
  }

  // 6. Update HUD (di luar canvas agar rekaman tetap bersih)
  updateHud(now, activeFilter);

  requestAnimationFrame(renderFrame);
}

// ==========================================
// 8. KONTROL UI & EVENT HANDLERS
// ==========================================
let toastTimer = null;
function showToast(msg) {
  toastEl.textContent = msg;
  toastEl.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.add("hidden"), 4000);
}

startBtn.addEventListener("click", async () => {
  startBtn.disabled = true;
  startStatus.textContent = "Menyiapkan kamera, MediaPipe Hands & audio...";

  try {
    await initAudioEngine();
    await startCamera(facingMode);
    handsInstance = initMediaPipeHands();

    startOverlay.classList.add("hidden");
    hudBottom.classList.remove("hidden");

    isRunning = true;
    lastFrameTime = performance.now();
    requestAnimationFrame(renderFrame);

    if (AUTO_RECORD_ON_START) {
      startRecording();
      showToast("Auto-record aktif! Arahkan gestur tangan ke kamera.");
    }
  } catch (err) {
    console.error(err);
    startBtn.disabled = false;
    startStatus.textContent = `Gagal memulai: ${err.message || err}`;
  }
});

recBtn.addEventListener("click", toggleRecording);

mirrorBtn.addEventListener("click", () => {
  mirrorMode = !mirrorMode;
  mirrorBtn.textContent = `Mirror: ${mirrorMode ? "ON" : "OFF"}`;
});

flipCamBtn.addEventListener("click", async () => {
  facingMode = facingMode === "user" ? "environment" : "user";
  mirrorMode = facingMode === "user";
  mirrorBtn.textContent = `Mirror: ${mirrorMode ? "ON" : "OFF"}`;
  latestLandmarks = [];
  try {
    await startCamera(facingMode);
    showToast(facingMode === "user" ? "Kamera Depan aktif" : "Kamera Belakang aktif");
  } catch (err) {
    showToast("Gagal mengganti kamera");
  }
});

muteBtn.addEventListener("click", () => {
  isMuted = !isMuted;
  if (speakerGain && audioCtx) {
    speakerGain.gain.setTargetAtTime(isMuted ? 0 : 1, audioCtx.currentTime, 0.02);
  }
  muteBtn.textContent = `Audio: ${isMuted ? "OFF" : "ON"}`;
});

window.addEventListener("keydown", (e) => {
  if (!isRunning) return;
  const key = e.key.toLowerCase();
  if (key === "r") toggleRecording();
  else if (key === "m") mirrorBtn.click();
  else if (key === "a") muteBtn.click();
});
