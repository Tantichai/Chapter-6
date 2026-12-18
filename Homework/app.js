// ถอดแท็บกีตาร์จากเสียงด้วย Spotify Basic Pitch (TensorFlow.js)
// ขั้นตอน: เสียง -> แปลงเป็น mono 22050 Hz -> โมเดล -> รวมเฟรมเป็นโน้ต -> เลือกสายและเฟรต -> วาดแท็บ / เล่น / ส่งออก

const { tf, BasicPitch, outputToNotesPoly, noteFramesToTime, Midi } = window.BasicPitchLib;

const MODEL_URL = 'model/model.json';
const SAMPLE_RATE = 22050;   // โมเดลถูกฝึกด้วยเสียงอัตรานี้เท่านั้น
const MAX_SECONDS = 60;      // จำกัดความยาวเพื่อไม่ให้เบราว์เซอร์ค้าง
const MAX_RECORD_SECONDS = 30;
const FRAME_MS = 256 / SAMPLE_RATE * 1000; // 1 เฟรมของโมเดล = ประมาณ 11.6 ms
const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];

// กีตาร์ 6 สาย ตั้งสายมาตรฐาน เรียงจากสาย 1 (บนสุดของแท็บ) ถึงสาย 6
const OPEN_STRINGS = [64, 59, 55, 50, 45, 40]; // E4 B3 G3 D3 A2 E2 เป็นเลข MIDI
const STRING_LABELS = ['e', 'B', 'G', 'D', 'A', 'E'];
const MAX_FRET = 20;
const MAX_STRETCH = 4;   // ระยะกางนิ้วมากที่สุด (เฟรต)
const SAME_START = 0.05; // โน้ตที่เริ่มห่างกันไม่เกินนี้ (วินาที) ถือว่าดีดพร้อมกัน

const $ = (id) => document.getElementById(id);
const sliders = [$('onset'), $('frame'), $('minLen')];
const settings = [...sliders, $('harmonic')];

let basicPitch = null;   // ตัวโมเดล
let audioCtx = null;
let audio = null;        // AudioBuffer ที่แปลงแล้ว
let modelOutput = null;  // { frames, onsets } ความน่าจะเป็นที่โมเดลให้มา
let notes = [];          // โน้ตที่ถอดได้
let recorder = null;
let playback = null;     // สิ่งที่กำลังเล่นอยู่
let view = null;         // สเกลของภาพ ใช้ตอนวาดเส้นเวลา

const noteName = (midi) => NOTE_NAMES[midi % 12] + (Math.floor(midi / 12) - 1);

function setStatus(text, isError = false) {
  $('status').textContent = text;
  $('status').className = isError ? 'error' : '';
}

function setBusy(busy) {
  const noModel = !basicPitch;
  $('fileInput').disabled = busy || noModel;
  $('fileLabel').classList.toggle('off', busy || noModel);
  $('sampleBtn').disabled = busy || noModel;
  $('recordBtn').disabled = busy || noModel;
  settings.forEach((s) => { s.disabled = busy || !modelOutput; });
  $('playOriginal').disabled = busy || !audio;
  $('playNotes').disabled = $('downloadTab').disabled = $('downloadMidi').disabled = busy || !notes.length;
  $('progress').classList.toggle('on', busy && !noModel);
}

function getAudioContext() {
  if (!audioCtx) audioCtx = new AudioContext();
  audioCtx.resume();
  return audioCtx;
}

// ---------- 1. เตรียมเสียง ----------
// OfflineAudioContext ช่วยแปลง sample rate และรวม stereo เป็น mono ให้อัตโนมัติ
async function prepareAudio(arrayBuffer) {
  const decoded = await getAudioContext().decodeAudioData(arrayBuffer);
  const seconds = Math.min(decoded.duration, MAX_SECONDS);
  const offline = new OfflineAudioContext(1, Math.ceil(seconds * SAMPLE_RATE), SAMPLE_RATE);
  const source = offline.createBufferSource();
  source.buffer = decoded;
  source.connect(offline.destination);
  source.start();
  return { buffer: await offline.startRendering(), wasCut: decoded.duration > MAX_SECONDS };
}

// ---------- 2. รันโมเดล ----------
// โมเดลให้ผล 2 ชุดที่เราใช้ แต่ละชุดเป็นตาราง [เวลา][88 คีย์ของเปียโน]
//   onsets = โอกาสที่โน้ต "เริ่มดัง" ในเฟรมนั้น, frames = โอกาสที่โน้ต "กำลังดังอยู่"
async function runModel(buffer) {
  const frames = [];
  const onsets = [];
  tf.engine().startScope(); // คืนหน่วยความจำของ tensor ทั้งหมดเมื่อจบ
  try {
    await basicPitch.evaluateModel(
      buffer,
      (f, o) => { frames.push(...f); onsets.push(...o); },
      (percent) => { $('progress').value = percent; },
    );
  } finally {
    tf.engine().endScope();
  }
  return { frames, onsets };
}

// ---------- 3. แปลงความน่าจะเป็นเป็นโน้ต ----------
// แยกจากการรันโมเดล เพื่อให้เลื่อน slider แล้วเห็นผลทันทีโดยไม่ต้องรันโมเดลใหม่
function extractNotes() {
  const [onset, frame, minLen] = sliders.map((s) => Number(s.value));
  const events = outputToNotesPoly(modelOutput.frames, modelOutput.onsets, onset, frame, minLen);
  notes = noteFramesToTime(events).sort((a, b) => a.startTimeSeconds - b.startTimeSeconds);
  // ตัดโน้ตที่อยู่นอกช่วงเสียงของกีตาร์
  notes = notes.filter((n) => n.pitchMidi >= OPEN_STRINGS[5] && n.pitchMidi <= OPEN_STRINGS[0] + MAX_FRET);
  if ($('harmonic').checked) notes = removeHarmonics(notes);
  assignFrets(notes);
}

// เครื่องดนตรีหนึ่งโน้ตมีเสียงฮาร์มอนิก (2, 3, 4, 5, 6, 8 เท่าของความถี่) ดังเบา ๆ ตามมาด้วย
// โมเดลบางครั้งนับเป็นโน้ตจริง จึงตัดทิ้งเมื่อ "เริ่มขณะโน้ตตัวล่างยังดังอยู่" และ "เบากว่าโน้ตตัวล่างเกินครึ่ง"
function removeHarmonics(list) {
  const INTERVALS = [12, 19, 24, 28, 31, 36]; // ระยะห่างเป็นครึ่งเสียงของฮาร์มอนิกแต่ละตัว
  const WEAKER_THAN = 0.5;                    // สัดส่วนความแรงเทียบกับโน้ตตัวล่าง
  return list.filter((n) => !list.some((base) =>
    INTERVALS.includes(n.pitchMidi - base.pitchMidi)
    && n.startTimeSeconds >= base.startTimeSeconds - SAME_START
    && n.startTimeSeconds < base.startTimeSeconds + base.durationSeconds
    && n.amplitude < base.amplitude * WEAKER_THAN));
}

// ---------- 4. เลือกสายและเฟรต ----------
// โน้ตเดียวกันเล่นได้หลายตำแหน่งบนคอกีตาร์ จึงต้องเลือกตำแหน่งที่มือเล่นได้จริง

// หาวิธีกดทุกแบบของโน้ตที่ดีดพร้อมกัน: หนึ่งสายต่อหนึ่งโน้ต และกางนิ้วไม่เกินกำหนด
function findShapes(group) {
  const shapes = [];
  const place = (index, used) => {
    if (index === group.length) {
      const pressed = used.map((u) => u.fret).filter((f) => f > 0); // สายเปล่าไม่ต้องใช้นิ้ว
      const low = pressed.length ? Math.min(...pressed) : null;
      const stretch = pressed.length ? Math.max(...pressed) - low : 0;
      if (stretch > MAX_STRETCH) return;
      // ยิ่งกดเฟรตสูงหรือกางนิ้วกว้าง ยิ่งเล่นยาก
      const cost = stretch + pressed.reduce((sum, f) => sum + f * 0.3, 0);
      shapes.push({ used, position: low, cost });
      return;
    }
    OPEN_STRINGS.forEach((open, string) => {
      const fret = group[index].pitchMidi - open;
      if (fret < 0 || fret > MAX_FRET || used.some((u) => u.string === string)) return;
      place(index + 1, [...used, { string, fret }]);
    });
  };
  place(0, []);
  return shapes.sort((a, b) => a.cost - b.cost).slice(0, 30);
}

// Dynamic programming: เลือกลำดับวิธีกดที่ "กดง่าย" และ "เลื่อนมือน้อย" ที่สุดทั้งเพลง
function assignFrets(list) {
  const groups = [];
  list.forEach((n) => {
    n.string = null; n.fret = null;
    const last = groups[groups.length - 1];
    if (last && n.startTimeSeconds - last[0].startTimeSeconds <= SAME_START) last.push(n);
    else groups.push([n]);
  });

  let paths = [{ cost: 0, position: 1, shape: null, previous: null }];
  groups.forEach((group) => {
    let shapes = findShapes(group);
    while (!shapes.length) { // กดพร้อมกันไม่ได้ ให้ตัดโน้ตที่เบาที่สุดออกจากแท็บ
      group.splice(group.indexOf(group.reduce((a, b) => (a.amplitude < b.amplitude ? a : b))), 1);
      shapes = findShapes(group);
    }
    paths = shapes.map((shape) => {
      const options = paths.map((p) => {
        const position = shape.position ?? p.position; // ถ้าเป็นสายเปล่าล้วน มืออยู่ที่เดิม
        return { cost: p.cost + shape.cost + Math.abs(position - p.position), position, shape, previous: p };
      });
      return options.reduce((a, b) => (b.cost < a.cost ? b : a));
    });
  });

  let best = paths.reduce((a, b) => (b.cost < a.cost ? b : a));
  for (let g = groups.length - 1; g >= 0; g--) { // ย้อนรอยเส้นทางที่ดีที่สุด
    groups[g].forEach((n, i) => Object.assign(n, best.shape.used[i]));
    best = best.previous;
  }
}

function showResult(prefix = '') {
  extractNotes();
  drawTab();
  $('tableBody').replaceChildren(...notes.map((n) => {
    const tr = document.createElement('tr');
    [n.startTimeSeconds.toFixed(2), noteName(n.pitchMidi),
      n.string === null ? '-' : n.string + 1, n.fret ?? '-', n.durationSeconds.toFixed(2), n.amplitude.toFixed(2)]
      .forEach((text) => { tr.insertCell().textContent = text; });
    return tr;
  }));
  if (!notes.length) {
    setStatus('ไม่พบโน้ต ลองลดค่าความมั่นใจ หรือใช้เสียงกีตาร์ที่ชัดกว่านี้');
    return;
  }
  const skipped = notes.filter((n) => n.string === null).length;
  setStatus(`${prefix}พบ ${notes.length} โน้ต ในเสียงยาว ${audio.duration.toFixed(1)} วินาที`
    + (skipped ? ` มี ${skipped} โน้ตที่กดพร้อมโน้ตอื่นไม่ได้ จึงไม่อยู่ในแท็บ` : ''));
}

async function analyze(arrayBuffer) {
  stopPlayback();
  audio = null; modelOutput = null; notes = [];
  drawTab();
  $('tableBody').replaceChildren();
  $('progress').value = 0;
  setBusy(true);
  try {
    setStatus('กำลังเตรียมเสียง…');
    let prepared;
    try {
      prepared = await prepareAudio(arrayBuffer);
    } catch {
      throw new Error('เปิดไฟล์นี้ไม่ได้ ลองใช้ไฟล์ WAV, MP3 หรือ OGG');
    }
    const samples = prepared.buffer.getChannelData(0);
    if (prepared.buffer.duration < 0.5) throw new Error('เสียงสั้นเกินไป ต้องยาวอย่างน้อยครึ่งวินาที');
    if (!samples.some((v) => Math.abs(v) > 0.005)) throw new Error('แทบไม่มีเสียงในไฟล์นี้ ตรวจไมโครโฟนหรือลองไฟล์อื่น');

    setStatus('กำลังฟังและถอดโน้ต…');
    const t0 = performance.now();
    const output = await runModel(prepared.buffer);
    const seconds = ((performance.now() - t0) / 1000).toFixed(1);
    audio = prepared.buffer;
    modelOutput = output;
    const cut = prepared.wasCut ? `ใช้เฉพาะ ${MAX_SECONDS} วินาทีแรก ` : '';
    showResult(`${cut}ใช้เวลา ${seconds} วินาที `);
  } catch (err) {
    console.error(err);
    setStatus(err.message, true);
  } finally {
    setBusy(false);
  }
}

// ---------- 5. วาดแท็บ ----------
function setupCanvas(canvas, width, height) {
  const ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
  const ctx = canvas.getContext('2d');
  ctx.scale(ratio, ratio);
  return ctx;
}

function drawTab(currentTime = null) {
  const LABEL_WIDTH = 40, TOP = 12, GAP = 38, AXIS = 28;
  const height = TOP + GAP * 6 + AXIS;
  const lineY = (string) => TOP + GAP * (string + 0.5);
  const drawStrings = (c, width) => OPEN_STRINGS.forEach((_, string) => {
    const thickness = 1 + string * 0.4; // สายต่ำหนากว่าสายสูง
    c.fillStyle = '#8b97b3';
    c.fillRect(0, lineY(string) - thickness / 2, width, thickness);
  });

  if (currentTime === null) {
    const duration = audio ? audio.duration : 8;
    view = { duration, width: Math.max($('roll').clientWidth, Math.ceil(duration * 160)) };
    const k = setupCanvas($('keys'), LABEL_WIDTH, height);
    k.fillStyle = '#17223f';
    k.font = '600 16px sans-serif';
    STRING_LABELS.forEach((label, string) => k.fillText(label, 14, lineY(string) + 5));
    k.fillRect(LABEL_WIDTH - 3, lineY(0), 3, GAP * 5);
  }

  const { duration, width } = view;
  const c = setupCanvas($('notes'), width, height);
  const x = (t) => (t / duration) * width;
  c.font = '12px sans-serif';
  for (let s = 0; s < duration; s++) {
    c.fillStyle = '#d5dcea';
    c.fillRect(x(s), lineY(0), 1, GAP * 5);
    c.fillStyle = '#52607f';
    c.fillText(`${s}s`, x(s) + 4, height - 8);
  }
  drawStrings(c, width);

  const onTab = notes.filter((n) => n.string !== null);
  onTab.forEach((n) => {
    // เสียงบนสายเดียวกันหยุดเมื่อดีดโน้ตถัดไปบนสายนั้น
    const next = onTab.find((m) => m.string === n.string && m.startTimeSeconds > n.startTimeSeconds);
    const end = Math.min(n.startTimeSeconds + n.durationSeconds, next ? next.startTimeSeconds : Infinity);
    const sounding = currentTime !== null && currentTime >= n.startTimeSeconds && currentTime < end;
    const left = x(n.startTimeSeconds);
    const y = lineY(n.string);
    c.fillStyle = sounding ? '#f3b6cb' : '#b9c8f0'; // แถบอ่อน = เสียงยังดังอยู่
    c.fillRect(left, y - 5, Math.max(x(end) - left - 2, 2), 10);
    c.fillStyle = sounding ? '#d6336c' : '#2c55c9'; // เลข = เฟรตที่กด (0 = สายเปล่า)
    c.fillRect(left, y - 11, n.fret > 9 ? 25 : 17, 22);
    c.fillStyle = '#ffffff';
    c.font = '600 15px sans-serif';
    c.fillText(n.fret, left + 4, y + 5);
  });
  if (currentTime !== null) {
    c.fillStyle = '#d6336c';
    c.fillRect(x(currentTime), 0, 2, height - AXIS);
  }
}

// ---------- 6. เล่นเสียง ----------
function stopPlayback() {
  if (!playback) return;
  cancelAnimationFrame(playback.raf);
  playback.nodes.forEach((n) => { try { n.stop(); } catch { /* หยุดไปแล้ว */ } });
  playback.out.disconnect();
  playback.button.textContent = playback.label;
  playback.button.classList.remove('active');
  playback = null;
  drawTab();
}

function startPlayback(button, createNodes) {
  const pressedWhilePlaying = playback && playback.button === button;
  stopPlayback();
  if (pressedWhilePlaying) return; // กดปุ่มเดิมซ้ำ = หยุด
  const ctx = getAudioContext();
  const out = ctx.createGain();
  out.connect(ctx.destination);
  const startAt = ctx.currentTime + 0.1;
  playback = { button, label: button.textContent, out, nodes: createNodes(ctx, out, startAt), raf: 0 };
  button.textContent = 'หยุดเล่น';
  button.classList.add('active');
  const tick = () => {
    const t = ctx.currentTime - startAt;
    if (t > audio.duration) { stopPlayback(); return; }
    drawTab(Math.max(t, 0));
    const roll = $('roll'); // เลื่อนภาพตามเส้นเวลาเมื่อเพลงยาวกว่าหน้าจอ
    const px = (t / view.duration) * view.width;
    if (px > roll.scrollLeft + roll.clientWidth || px < roll.scrollLeft) roll.scrollLeft = px - 40;
    playback.raf = requestAnimationFrame(tick);
  };
  tick();
}

function originalNodes(ctx, out, startAt) {
  const source = ctx.createBufferSource();
  source.buffer = audio;
  source.connect(out);
  source.start(startAt);
  return [source];
}

// สังเคราะห์เสียงสายกีตาร์ด้วยอัลกอริทึม Karplus-Strong:
// เริ่มจากเสียงรบกวนสั้น ๆ (การดีด) แล้ววนเฉลี่ยค่ากับตัวเองจนค่อย ๆ นุ่มและเบาลงเหมือนสายสั่น
function pluck(ctx, midi, seconds) {
  const rate = ctx.sampleRate;
  const buffer = ctx.createBuffer(1, Math.ceil(rate * seconds), rate);
  const y = buffer.getChannelData(0);
  const period = rate / (440 * 2 ** ((midi - 69) / 12)) - 0.5; // ความยาวคลื่นเป็นจำนวน sample
  const whole = Math.floor(period);
  const part = period - whole; // เศษที่เหลือ ใช้เฉลี่ยเพื่อให้เสียงไม่เพี้ยน
  let previous = 0;
  for (let i = 0; i < y.length; i++) {
    if (i <= whole) { y[i] = Math.random() * 2 - 1; continue; }
    const delayed = (1 - part) * y[i - whole] + part * (y[i - whole - 1] ?? 0);
    y[i] = 0.498 * (delayed + previous);
    previous = delayed;
  }
  return buffer;
}

// เล่นโน้ตที่ถอดได้ ใช้ฟังเทียบกับต้นฉบับว่าโมเดลถอดถูกไหม
function guitarNodes(ctx, out, startAt) {
  out.gain.value = 0.4;
  return notes.filter((n) => n.string !== null).map((n) => {
    const start = startAt + Math.max(n.startTimeSeconds, 0);
    const end = start + n.durationSeconds;
    const source = ctx.createBufferSource();
    const gain = ctx.createGain();
    source.buffer = pluck(ctx, n.pitchMidi, n.durationSeconds + 0.1);
    gain.gain.setValueAtTime(n.amplitude, start);
    gain.gain.setValueAtTime(n.amplitude, end);
    gain.gain.linearRampToValueAtTime(0, end + 0.08);
    source.connect(gain).connect(out);
    source.start(start);
    return source;
  });
}

// ---------- 7. ส่งออกไฟล์ ----------
function saveFile(data, type, name) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([data], { type }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function downloadMidi() {
  const midi = new Midi();
  const track = midi.addTrack();
  track.instrument.number = 25; // กีตาร์โปร่งสายเหล็ก
  notes.forEach((n) => track.addNote({
    midi: n.pitchMidi,
    time: Math.max(n.startTimeSeconds, 0),
    duration: n.durationSeconds,
    velocity: Math.min(n.amplitude, 1),
  }));
  saveFile(midi.toArray(), 'audio/midi', 'guitar.mid');
}

// แท็บแบบข้อความ: 1 ช่อง = 0.125 วินาที และขึ้นบรรทัดใหม่ทุก 64 ช่อง
function buildTabText() {
  const STEP = 0.125, LINE = 64;
  const onTab = notes.filter((n) => n.string !== null);
  const rows = OPEN_STRINGS.map(() => []);
  let column = 0;
  let last = null;
  onTab.forEach((n) => {
    if (last === null || n.startTimeSeconds - last > SAME_START) {
      const longest = Math.max(...rows.map((r) => r.length));
      column = Math.max(Math.round(n.startTimeSeconds / STEP), last === null ? 0 : longest + 1);
      last = n.startTimeSeconds;
    }
    const row = rows[n.string];
    while (row.length < column) row.push('-');
    row.push(...String(n.fret));
  });
  const total = Math.max(...rows.map((r) => r.length)) + 1;
  const blocks = [];
  for (let from = 0; from < total; from += LINE) {
    blocks.push(rows.map((row, i) =>
      `${STRING_LABELS[i]}|${row.join('').padEnd(total, '-').slice(from, from + LINE)}|`).join('\n'));
  }
  return blocks.join('\n\n') + '\n';
}

// ---------- 8. อัดเสียงจากไมโครโฟน ----------
async function toggleRecording() {
  if (recorder) { recorder.stop(); return; }
  stopPlayback();
  setBusy(true);
  let stream;
  try {
    // ปิดตัวกรองของเบราว์เซอร์ เพราะมันออกแบบมาสำหรับเสียงพูดและทำให้เสียงดนตรีเพี้ยน
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
  } catch {
    setBusy(false);
    setStatus('ใช้ไมโครโฟนไม่ได้ ให้อนุญาตไมโครโฟนในเบราว์เซอร์ และเปิดหน้านี้ผ่าน localhost', true);
    return;
  }
  const chunks = [];
  recorder = new MediaRecorder(stream);
  const timer = setTimeout(() => recorder.stop(), MAX_RECORD_SECONDS * 1000);
  recorder.ondataavailable = (e) => chunks.push(e.data);
  recorder.onstop = async () => {
    clearTimeout(timer);
    stream.getTracks().forEach((t) => t.stop());
    recorder = null;
    $('recordBtn').textContent = 'อัดเสียง';
    $('recordBtn').classList.remove('active');
    await analyze(await new Blob(chunks).arrayBuffer());
  };
  recorder.start();
  $('recordBtn').disabled = false;
  $('recordBtn').textContent = 'หยุดอัดและถอดโน้ต';
  $('recordBtn').classList.add('active');
  $('progress').classList.remove('on');
  setStatus(`กำลังอัดเสียง เล่นกีตาร์ได้เลย (ไม่เกิน ${MAX_RECORD_SECONDS} วินาที)`);
}

// ---------- เชื่อมปุ่มต่าง ๆ ----------
function updateSliderLabels() {
  $('onsetOut').textContent = Number($('onset').value).toFixed(2);
  $('frameOut').textContent = Number($('frame').value).toFixed(2);
  $('minLenOut').textContent = `${Math.round($('minLen').value * FRAME_MS)} ms`;
}

$('fileInput').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (file) await analyze(await file.arrayBuffer());
  e.target.value = ''; // ให้เลือกไฟล์เดิมซ้ำได้
});
$('sampleBtn').addEventListener('click', async () => {
  const res = await fetch('samples/ode-to-joy-guitar.wav');
  await analyze(await res.arrayBuffer());
});
$('recordBtn').addEventListener('click', toggleRecording);
$('playOriginal').addEventListener('click', () => startPlayback($('playOriginal'), originalNodes));
$('playNotes').addEventListener('click', () => startPlayback($('playNotes'), guitarNodes));
$('downloadMidi').addEventListener('click', downloadMidi);
$('downloadTab').addEventListener('click', () => saveFile(buildTabText(), 'text/plain', 'guitar-tab.txt'));
settings.forEach((s) => {
  s.addEventListener('input', updateSliderLabels);
  s.addEventListener('change', () => { stopPlayback(); showResult(); setBusy(false); });
});
window.addEventListener('resize', () => { if (!playback) drawTab(); });

async function main() {
  updateSliderLabels();
  drawTab();
  if (location.protocol === 'file:') {
    setStatus('เปิดไฟล์ตรง ๆ ไม่ได้ ให้รัน python -m http.server 8000 แล้วเข้า http://localhost:8000', true);
    return;
  }
  try {
    const model = await tf.loadGraphModel(MODEL_URL);
    basicPitch = new BasicPitch(model);
    setStatus('โมเดลพร้อมแล้ว เลือกไฟล์ อัดเสียง หรือลองเพลงตัวอย่าง');
  } catch (err) {
    console.error(err);
    setStatus('โหลดโมเดลไม่สำเร็จ ตรวจว่ามีโฟลเดอร์ model แล้วรีเฟรชหน้านี้', true);
  }
  setBusy(false);
}

main();
