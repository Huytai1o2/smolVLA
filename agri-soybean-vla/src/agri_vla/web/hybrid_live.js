const $ = (id) => document.getElementById(id);
const instruction = $("instruction");
const levels = ["OFF", "LOW", "MEDIUM", "HIGH"];
const clock = new Intl.DateTimeFormat("vi-VN", { timeStyle: "medium" });
let savedResultTime = null;
let instructionState = null;
let hasDraft = false;
let sendingInstruction = false;
let submissionVersion = 0;

const cameras = [1, 2, 3].map((number) => {
  const card = document.createElement("article");
  card.className = "zone-card";
  card.innerHTML = `
    <div class="drop-zone camera-feed">
      <img alt="Camera vùng ${number}" hidden>
      <span class="placeholder">N/A</span>
    </div>
    <div class="zone-meta"><strong>Vùng ${number}</strong><time></time></div>`;
  $("cameraZones").append(card);
  return {
    number,
    image: card.querySelector("img"),
    placeholder: card.querySelector(".placeholder"),
    time: card.querySelector("time"),
    timestamp: null,
  };
});

async function fetchJson(path, options) {
  const response = await fetch(path, { cache: "no-store", ...options });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

function clearFrame(camera) {
  URL.revokeObjectURL(camera.image.src);
  camera.timestamp = null;
  camera.image.removeAttribute("src");
  camera.image.hidden = true;
  camera.placeholder.hidden = false;
  camera.time.textContent = "";
  camera.time.removeAttribute("datetime");
}

async function showFrame(camera, timestamp) {
  if (timestamp === camera.timestamp) return;
  if (timestamp === null) {
    clearFrame(camera);
    return;
  }

  try {
    const response = await fetch(`/frames/cam${camera.number}`, { cache: "no-store" });
    if (!response.ok || response.status === 204) {
      clearFrame(camera);
      return;
    }
    const capturedAt = new Date(Number(response.headers.get("X-Captured-At-Us")) / 1000);
    const image = await response.blob();
    URL.revokeObjectURL(camera.image.src);
    camera.timestamp = response.headers.get("X-Captured-At-Us");
    camera.image.onload = () => {
      camera.image.hidden = false;
      camera.placeholder.hidden = true;
      camera.time.dateTime = capturedAt.toISOString();
      camera.time.textContent = clock.format(capturedAt);
    };
    camera.image.onerror = () => clearFrame(camera);
    camera.image.src = URL.createObjectURL(image);
  } catch {
    clearFrame(camera);
  }
}

function missingZones(timestamps) {
  return cameras.filter(({ number }) => timestamps[number - 1] === null).map(({ number }) => number);
}

function showResult(result) {
  if (!result) {
    if (savedResultTime === null) return;
    savedResultTime = null;
    $("quantizedAction").textContent = "N/A";
    $("modelDetail").textContent = "N/A";
    $("usedInstruction").textContent = "N/A";
    $("resultTime").hidden = true;
    $("valveResults").hidden = true;
    return;
  }
  if (savedResultTime === result.completed_at_ms) return;
  savedResultTime = result.completed_at_ms;
  const prediction = result.prediction;
  const actions = prediction.quantized_action;
  $("quantizedAction").textContent = `[${actions.join(", ")}]`;
  $("modelDetail").textContent = prediction.continuous_action
    ? `[${prediction.continuous_action.map((value) => value.toFixed(3)).join(", ")}]`
    : prediction.request_id;
  $("usedInstruction").textContent = result.instruction || "(trống)";
  const missing = missingZones(result.captured_at_us);
  const fallback = missing.length ? ` · Dùng ảnh đen ở vùng ${missing.join(", ")}` : "";
  $("resultTime").textContent = `${clock.format(result.completed_at_ms)} · ${(result.elapsed_ms / 1000).toFixed(2)} giây suy luận${fallback}`;
  $("resultTime").hidden = false;

  const cards = actions.map((action, index) => {
    const card = document.createElement("article");
    card.className = `valve ${action > 0 ? "open" : ""}`;
    const heading = document.createElement("h3");
    heading.textContent = `Vùng ${index + 1}`;
    const level = document.createElement("div");
    level.className = "level";
    level.textContent = `${levels[action]} · ${action}`;
    card.append(heading, level);
    if (prediction.predicted_wilt) {
      const wilt = document.createElement("p");
      wilt.textContent = `Héo dự đoán ${prediction.predicted_wilt[index]}/4`;
      card.append(wilt);
    }
    return card;
  });
  $("valveResults").replaceChildren(...cards);
  $("valveResults").hidden = false;
}

function showStatus(element, message) {
  if (element.textContent !== message) element.textContent = message;
}

function showInstruction() {
  const state = instructionState;
  if (!state) return;
  if (!hasDraft && !sendingInstruction && instruction.value !== state.instruction) {
    instruction.value = state.instruction;
  }

  let tone = "idle";
  let message = "Đang chờ lượt suy luận.";
  if (sendingInstruction) {
    message = "Đang gửi lệnh…";
  } else if (state.instruction) {
    tone = hasDraft ? "idle" : "ready";
    message = hasDraft ? "Nhấn Enter để thay lệnh đã gửi." : "Đã gửi lệnh cho lượt suy luận.";
  } else if (state.running_instruction === "" || (!state.running && state.result?.instruction === "")) {
    tone = "empty";
    message = state.running ? "Đang suy luận với lệnh trống." : "Lượt vừa rồi suy luận với lệnh trống.";
  } else if (hasDraft) {
    message = "Nhấn Enter để gửi lệnh.";
  } else if (state.result?.instruction) {
    message = "Đã dùng lệnh. Có thể nhập lệnh tiếp theo.";
  }
  $("instructionPanel").dataset.state = tone;
  showStatus($("instructionStatus"), message);
}

async function poll() {
  const version = sendingInstruction ? null : submissionVersion;
  const modelStatus = $("modelStatus");
  try {
    const state = await fetchJson("/api/live");
    if (version === submissionVersion && !sendingInstruction) {
      instructionState = state;
      showInstruction();
    }
    instruction.disabled = false;
    showResult(state.result);
    const { model, frames } = state;
    const native = Boolean(model.model_name);
    showStatus($("liveModelName"), `${model.model_name || "Hybrid Full TRAIN"} · ${model.device.toUpperCase()}`);
    showStatus($("modelDetailLabel"), native ? "Action liên tục" : "Yêu cầu model đọc được");
    const missing = missingZones(frames);
    await Promise.all(cameras.map((camera, index) => showFrame(camera, frames[index])));
    showStatus($("cameraStatus"), missing.length ? `Dùng ảnh đen cho vùng ${missing.join(", ")}.` : "Đã nhận đủ ba camera.");
    modelStatus.className = `status ${model.status}`;
    showStatus(modelStatus.querySelector("span"), model.status === "ready" ? "Model sẵn sàng" :
      model.status === "error" ? "Model tải lỗi" : "Đang tải model");

    let cycleMessage = `Suy luận tự động mỗi ${state.interval_seconds} giây.`;
    if (model.error || state.error) cycleMessage = model.error || state.error;
    else if (model.status !== "ready") cycleMessage = "Đang chờ model.";
    else if (state.running) cycleMessage = "Đang suy luận…";
    else if (state.waiting_for_instruction) cycleMessage = "Đang chờ câu lệnh.";
    showStatus($("cycleStatus"), cycleMessage);

  } catch (error) {
    modelStatus.className = "status error";
    showStatus(modelStatus.querySelector("span"), "Backend mất kết nối");
    showStatus($("cycleStatus"), error.message);
  } finally {
    setTimeout(poll, 1000);
  }
}

instruction.addEventListener("input", () => {
  hasDraft = true;
  $("instructionError").hidden = true;
  showInstruction();
});

instruction.addEventListener("keydown", async (event) => {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing || event.keyCode === 229) return;
  event.preventDefault();
  if (instruction.disabled || instruction.readOnly || sendingInstruction || event.repeat) return;

  const value = instruction.value.trim() ? instruction.value : "";
  const errorMessage = $("instructionError");
  submissionVersion += 1;
  sendingInstruction = true;
  hasDraft = false;
  errorMessage.hidden = true;
  showInstruction();
  try {
    await fetchJson("/api/instruction", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ instruction: value, once: false }),
    });
    instructionState = { ...instructionState, instruction: value };
  } catch (error) {
    hasDraft = true;
    errorMessage.textContent = `Chưa gửi được câu lệnh. ${error.message}`;
    errorMessage.hidden = false;
  } finally {
    sendingInstruction = false;
    showInstruction();
  }
});

poll();

const micButton = $("micButton");
const idlePlaceholder = instruction.placeholder;
let recorder = null;

function setMic(state, placeholder = idlePlaceholder) {
  micButton.dataset.state = state;
  micButton.disabled = state === "busy";
  micButton.setAttribute("aria-label", state === "recording" ? "Dừng thu âm" : "Thu âm câu lệnh");
  instruction.readOnly = state !== "idle";
  instruction.placeholder = placeholder;
}

function toWav(samples, rate) {
  const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const text = (at, value) => [...value].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true); text(8, "WAVEfmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  text(36, "data"); view.setUint32(40, samples.length * 2, true);
  samples.forEach((s, i) => view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, s)) * 32767, true));
  return new Blob([view], { type: "audio/wav" });
}

async function convertToWav(blob) {
  const context = new AudioContext();
  try {
    const decoded = await context.decodeAudioData(await blob.arrayBuffer());
    const offline = new OfflineAudioContext(1, Math.ceil(decoded.duration * 16000), 16000);
    const source = offline.createBufferSource();
    source.buffer = decoded;
    source.connect(offline.destination);
    source.start();
    return toWav((await offline.startRendering()).getChannelData(0), 16000);
  } finally {
    context.close();
  }
}

function showMicError(message) {
  $("instructionError").textContent = message;
  $("instructionError").hidden = false;
}

async function startRecording() {
  let stream;
  micButton.disabled = true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const chunks = [];
    const previous = { value: instruction.value, draft: hasDraft };
    recorder = new MediaRecorder(stream);
    recorder.ondataavailable = (event) => chunks.push(event.data);
    recorder.onstop = async () => {
      clearTimeout(timer);
      stream.getTracks().forEach((track) => track.stop());
      setMic("busy", "Đang chuyển giọng nói thành chữ…");
      try {
        const body = await convertToWav(new Blob(chunks, { type: recorder.mimeType }));
        const { text } = await fetchJson("/api/transcribe", {
          method: "POST", headers: { "Content-Type": "audio/wav" }, body,
        });
        if (!text) throw new Error("Không nghe được câu lệnh.");
        instruction.value = text;
      } catch (error) {
        instruction.value = previous.value;
        hasDraft = previous.draft;
        showMicError(error.message);
      }
      setMic("idle");
      instruction.focus();
      showInstruction();
    };
    recorder.start();
    const timer = setTimeout(() => recorder.state === "recording" && recorder.stop(), 15000);
    hasDraft = true;          // không cho vòng poll ghi đè ô lệnh
    instruction.value = "";
    $("instructionError").hidden = true;
    setMic("recording", "Đang nghe…");
  } catch {
    stream?.getTracks().forEach((track) => track.stop());
    setMic("idle");
    showMicError("Không mở được micro. Hãy kiểm tra quyền của trình duyệt.");
  }
}

micButton.addEventListener("click", () => {
  if (recorder?.state === "recording") recorder.stop();
  else if (micButton.dataset.state === "idle") startRecording();
});

fetchJson("/api/speech")
  .then(({ available }) => { micButton.disabled = !available; })
  .catch(() => { });
