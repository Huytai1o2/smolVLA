const state = { ready: false, images: [null, null, null], target: null };
const $ = (id) => document.getElementById(id);
const levels = ["OFF", "LOW", "MEDIUM", "HIGH"];
const percent = new Intl.NumberFormat("vi-VN", { style: "percent", maximumFractionDigits: 2 });

function showError(message = "") {
  $("formError").textContent = message;
  $("formError").hidden = !message;
}

function clearExample() {
  state.target = null;
  $("samplePicker").value = "";
  $("expectedTarget").textContent = "";
  $("resultPanel").hidden = true;
}

function showImage(index, src, card) {
  state.images[index] = src;
  const preview = card.querySelector("img");
  preview.hidden = !src;
  if (src) preview.src = src;
  else preview.removeAttribute("src");
  card.querySelector(".placeholder").hidden = Boolean(src);
}

function createZones() {
  for (let index = 0; index < state.images.length; index += 1) {
    const card = document.createElement("article");
    card.className = "zone-card";
    card.innerHTML = `
      <label class="drop-zone" for="zone-${index}">
        <input id="zone-${index}" type="file" accept="image/png,image/jpeg,image/webp">
        <span class="placeholder"><strong>Chọn ảnh vùng ${index + 1}</strong>PNG, JPEG hoặc WebP</span>
        <img alt="Ảnh vùng ${index + 1}" hidden>
      </label>`;
    $("zoneInputs").appendChild(card);
    const input = card.querySelector("input");
    input.addEventListener("change", () => {
      clearExample();
      showError();
      showImage(index, null, card);
      const file = input.files[0];
      if (!file) return;
      if (file.size > 8 * 1024 * 1024) {
        showError(`Ảnh vùng ${index + 1} vượt quá 8 MiB.`);
        return;
      }
      const reader = new FileReader();
      reader.onload = () => {
        if (input.files[0] === file) showImage(index, reader.result, card);
      };
      reader.onerror = () => showError(`Không đọc được ảnh vùng ${index + 1}.`);
      reader.readAsDataURL(file);
    });
  }
}

async function fetchJson(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

async function pollStatus() {
  const badge = $("modelStatus");
  try {
    const data = await fetchJson("/api/status", { cache: "no-store" });
    state.ready = data.status === "ready";
    badge.className = `status ${data.status}`;
    badge.querySelector("span").textContent = state.ready ? "Model sẵn sàng" :
      data.status === "error" ? "Model tải lỗi" : "Đang tải model";
    $("runButton").disabled = !state.ready;
    $("modelIdentity").textContent = data.checkpoint;
    const validation = data.validation;
    const notice = $("modelNotice");
    notice.textContent = data.error || (validation ?
      `VALID720 · Đúng từng vùng ${percent.format(validation.zone)} · Đúng cả ba vùng ${percent.format(validation.exact)}` : "");
    notice.hidden = !notice.textContent;
    if (data.status === "loading") setTimeout(pollStatus, 1000);
  } catch (error) {
    badge.className = "status error";
    badge.querySelector("span").textContent = "Backend mất kết nối";
    showError(error.message);
  }
}

async function loadExamples() {
  const { examples } = await fetchJson("/api/examples");
  if (!examples.length) return;
  const picker = $("samplePicker");
  examples.forEach((row, index) => picker.add(new Option(row.label, index)));
  $("samplePanel").hidden = false;
  picker.addEventListener("change", () => {
    if (picker.value === "") {
      clearExample();
      return;
    }
    const row = examples[Number(picker.value)];
    state.target = row.target_action;
    $("instruction").value = row.instruction;
    row.images.forEach((src, index) => {
      const card = $("zoneInputs").children[index];
      card.querySelector("input").value = "";
      showImage(index, src, card);
    });
    $("expectedTarget").textContent = `Đáp án mẫu TRAIN [${state.target.join(", ")}]`;
    $("resultPanel").hidden = true;
  });
}

function showResults(data, elapsed, expected) {
  const actions = data.quantized_action;
  $("latency").textContent = `${(elapsed / 1000).toFixed(2)} giây từ khi gửi đến khi nhận kết quả`;
  $("quantizedAction").textContent = `[${actions.join(", ")}]`;
  $("predictedRequest").textContent = data.request_id;
  $("targetComparison").textContent = expected ?
    `Đáp án [${expected.join(", ")}] · ${expected.every((v, i) => v === actions[i]) ? "Đúng cả ba vùng" : "Có vùng dự đoán sai"}` : "";
  const cards = actions.map((action, index) => {
    const card = document.createElement("article");
    card.className = `valve ${action > 0 ? "open" : ""}`;
    const heading = document.createElement("h3");
    heading.textContent = `Vùng ${index + 1}`;
    const level = document.createElement("div");
    level.className = "level";
    level.textContent = `${levels[action]} · ${action}`;
    const detail = document.createElement("p");
    detail.textContent = `Van ${action > 0 ? "MỞ" : "ĐÓNG"} · Héo dự đoán ${data.predicted_wilt[index]}/4`;
    card.append(heading, level, detail);
    return card;
  });
  $("valveResults").replaceChildren(...cards);
  $("resultPanel").hidden = false;
  $("resultPanel").scrollIntoView({ behavior: "smooth", block: "start" });
}

async function runInference() {
  const instruction = $("instruction").value.trim();
  if (!instruction || state.images.some(value => !value)) {
    showError("Hãy chọn đủ ba ảnh và nhập câu lệnh.");
    return;
  }
  showError();
  const button = $("runButton");
  button.disabled = true;
  button.textContent = "Đang suy luận…";
  const started = performance.now();
  const expected = state.target;
  try {
    const data = await fetchJson("/api/infer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ instruction, images: state.images }),
    });
    showResults(data, performance.now() - started, expected);
  } catch (error) {
    showError(error.message);
  } finally {
    button.disabled = !state.ready;
    button.textContent = "Chạy suy luận";
  }
}

createZones();
$("instruction").addEventListener("input", clearExample);
for (const button of document.querySelectorAll("[data-prompt]")) {
  button.addEventListener("click", () => {
    clearExample();
    $("instruction").value = button.dataset.prompt;
  });
}
$("runButton").addEventListener("click", runInference);
loadExamples().catch(() => { $("samplePanel").hidden = true; });
pollStatus();
