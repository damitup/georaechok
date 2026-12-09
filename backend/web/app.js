// 거래촉 웹 버전. 페이지와 API를 같은 FastAPI 서버가 제공하므로 상대 경로로 호출한다.
// 화면에 넣는 모든 외부 입력과 AI 응답은 textContent로만 표시해 HTML로 해석되지 않게 한다.
"use strict";

// 웹 버전 전용 입력 제한. 서버(backend/ai_analyzer.py)와 Extension은 5,000자까지 허용한다.
const MAX_TEXT_LENGTH = 500;
const REQUEST_TIMEOUT_MS = 30000; // 서버의 Gemini 제한 시간(25초)보다 길게 잡는다.

// 이미지 분석은 대화 분석보다 오래 걸린다. 서버의 이미지 분석 제한 시간(45초)보다 길게 잡는다.
const IMAGE_REQUEST_TIMEOUT_MS = 55000;
// 업로드 전 축소 기준. 긴 변이 이보다 크면 비율을 유지해 줄인다.
const MAX_IMAGE_SIDE = 1280;

const MAX_IMAGE_BYTES = 5 * 1024 * 1024;
const ALLOWED_IMAGE_TYPES = ["image/jpeg", "image/png", "image/webp"];

// 대화·이미지 분석 중 공통 안내. 예상 소요 시간은 표시하지 않는다.
const LOADING_MESSAGE = "잠시만 기다려 주세요.";

const RISK_LEVEL_LABELS ={ SAFE: "안전", CAUTION: "주의", DANGER: "위험" };
const RISK_LEVEL_CLASSES = { SAFE: "safe", CAUTION: "caution", DANGER: "danger" };

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------------------
// 탭
// ---------------------------------------------------------------------------
const tabs = [
  { tab: $("tab-chat"), panel: $("panel-chat") },
  { tab: $("tab-image"), panel: $("panel-image") },
];

function selectTab(index, moveFocus) {
  tabs.forEach(({ tab, panel }, i) => {
    const selected = i === index;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
    panel.hidden = !selected;
  });
  if (moveFocus) {
    tabs[index].tab.focus();
  }
}

tabs.forEach(({ tab }, index) => {
  tab.addEventListener("click", () => selectTab(index, false));
  // 좌우 방향키로 탭 이동 (WAI-ARIA 탭 패턴)
  tab.addEventListener("keydown", (event) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") {
      return;
    }
    event.preventDefault();
    const step = event.key === "ArrowRight" ? 1 : -1;
    selectTab((index + step + tabs.length) % tabs.length, true);
  });
});

// ---------------------------------------------------------------------------
// 대화 분석
// ---------------------------------------------------------------------------
const chatInput = $("chat-input");
const chatCounter = $("chat-counter");
const chatInputMessage = $("chat-input-message");
const chatPasteButton = $("chat-paste");
const chatClearButton = $("chat-clear");
const chatAnalyzeButton = $("chat-analyze");
const chatStatus = $("chat-status");
const chatError = $("chat-error");
const chatPlaceholder = $("chat-placeholder");
const chatResult = $("chat-result");
const chatRiskLevel = $("chat-risk-level");
const chatSafeMessage = $("chat-safe-message");
const chatSignalSection = $("chat-signal-section");
const chatSignalList = $("chat-signal-list");
const chatRecommendation = $("chat-recommendation");

let chatLoading = false;

const OVER_LIMIT_MESSAGE = `대화가 ${MAX_TEXT_LENGTH.toLocaleString("ko-KR")}자를 넘습니다. 분석할 대화 부분만 남기고 나머지는 지워 주세요.`;

// 입력은 자르지 않고, 제한을 넘으면 안내하고 분석 버튼만 막는다.
function updateChatCounter() {
  const length = chatInput.value.length;
  const over = length > MAX_TEXT_LENGTH;
  chatCounter.textContent = `${length.toLocaleString("ko-KR")} / ${MAX_TEXT_LENGTH.toLocaleString("ko-KR")}자`;
  chatCounter.classList.toggle("over", over);
  chatAnalyzeButton.disabled = chatLoading || over;
  if (over) {
    showInputMessage(OVER_LIMIT_MESSAGE);
  } else if (chatInputMessage.textContent === OVER_LIMIT_MESSAGE) {
    chatInputMessage.hidden = true;
  }
}

function showChatError(message) {
  chatError.textContent = message;
  chatError.hidden = false;
}

function resetChatOutput() {
  chatError.hidden = true;
  chatResult.hidden = true;
  chatStatus.textContent = "";
  chatPlaceholder.hidden = false;
}

function setChatLoading(loading) {
  chatLoading = loading;
  chatAnalyzeButton.classList.toggle("loading", loading);
  chatAnalyzeButton.querySelector(".btn-label").textContent = loading ? "분석 중..." : "분석하기";
  chatInput.readOnly = loading;
  chatClearButton.disabled = loading;
  chatPasteButton.disabled = loading;
  updateChatCounter();
}

async function requestJson(path, body, timeoutMs = REQUEST_TIMEOUT_MS) {
  let response;
  try {
    response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(timeoutMs),
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "TimeoutError") {
      throw new Error("분석 서버의 응답이 너무 늦습니다. 잠시 후 다시 시도해 주세요.");
    }
    throw new Error("분석 서버에 연결할 수 없습니다. 네트워크 상태를 확인한 뒤 다시 시도해 주세요.");
  }

  if (!response.ok) {
    // 서버가 보낸 사용자 안내 메시지({"detail": "..."})가 있으면 그대로 보여 준다.
    const errorBody = await response.json().catch(() => null);
    if (typeof errorBody?.detail === "string") {
      throw new Error(errorBody.detail);
    }
    throw new Error(`분석 서버에서 오류가 발생했습니다. (HTTP ${response.status})`);
  }
  return response.json();
}

function createTextElement(tagName, className, text) {
  const element = document.createElement(tagName);
  element.className = className;
  element.textContent = text;
  return element;
}

// 위험 신호 이름 > 근거(evidence) > 판단 이유(reason) 순서로 그린다. (Extension과 같은 순서)
function createSignalItem(signal) {
  const item = document.createElement("li");
  item.className = "signal";
  item.append(createTextElement("div", "signal-type", signal.type));

  const evidence = Array.isArray(signal.evidence) ? signal.evidence : [];
  if (evidence.length > 0) {
    item.append(createTextElement("div", "field-label", "실제 대화 근거"));
    for (const quote of evidence) {
      item.append(createTextElement("blockquote", "evidence", `"${quote}"`));
    }
  }

  item.append(createTextElement("div", "field-label", "판단 이유"));
  item.append(createTextElement("div", "reason", signal.reason));
  return item;
}

function showChatResult(result) {
  chatRiskLevel.textContent = RISK_LEVEL_LABELS[result.riskLevel] ?? result.riskLevel;

  chatResult.classList.remove("safe", "caution", "danger");
  const levelClass = RISK_LEVEL_CLASSES[result.riskLevel];
  if (levelClass !== undefined) {
    chatResult.classList.add(levelClass);
  }

  const signals = Array.isArray(result.signals) ? result.signals : [];
  const hasSignals = signals.length > 0;
  chatSafeMessage.hidden = hasSignals || result.riskLevel !== "SAFE";
  chatSignalSection.hidden = !hasSignals;
  chatSignalList.replaceChildren(...signals.map(createSignalItem));

  chatRecommendation.textContent = result.recommendation;
  chatPlaceholder.hidden = true;
  chatResult.hidden = false;
}

async function analyzeChat() {
  if (chatLoading) {
    return;
  }
  resetChatOutput();

  const text = chatInput.value.trim();
  if (text === "") {
    showChatError("분석할 대화를 입력해 주세요.");
    chatInput.focus();
    return;
  }

  setChatLoading(true);
  chatPlaceholder.hidden = true;
  chatStatus.textContent = LOADING_MESSAGE;
  try {
    showChatResult(await requestJson("/analyze", { text }));
    chatResult.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (error) {
    showChatError(error instanceof Error ? error.message : "알 수 없는 오류가 발생했습니다.");
    chatPlaceholder.hidden = false;
  } finally {
    chatStatus.textContent = "";
    setChatLoading(false);
  }
}

function showInputMessage(message) {
  chatInputMessage.textContent = message;
  chatInputMessage.hidden = false;
}

const MANUAL_PASTE_GUIDE = "입력창을 클릭한 뒤 Ctrl+V(Mac은 ⌘+V)로 직접 붙여넣어 주세요.";

// 클립보드의 텍스트를 커서 위치에 붙여넣는다. 사용자가 내용을 확인한 뒤 직접 분석하도록 자동 분석은 하지 않는다.
async function pasteFromClipboard() {
  chatInputMessage.hidden = true;

  // Clipboard API는 HTTPS 또는 localhost에서만 제공되며, 지원하지 않는 브라우저도 있다.
  if (!navigator.clipboard?.readText) {
    showInputMessage(`이 브라우저에서는 붙여넣기 버튼을 사용할 수 없습니다. ${MANUAL_PASTE_GUIDE}`);
    chatInput.focus();
    return;
  }

  let text;
  try {
    text = await navigator.clipboard.readText();
  } catch {
    // 사용자가 클립보드 접근 권한을 거부했거나 브라우저가 막은 경우
    showInputMessage(`클립보드 접근이 허용되지 않았습니다. ${MANUAL_PASTE_GUIDE}`);
    chatInput.focus();
    return;
  }

  if (text.trim() === "") {
    showInputMessage("클립보드에 복사된 텍스트가 없습니다. 거래 대화를 복사한 뒤 다시 눌러 주세요.");
    chatInput.focus();
    return;
  }

  chatInput.focus();
  chatInput.setRangeText(text, chatInput.selectionStart, chatInput.selectionEnd, "end");
  resetChatOutput();
  updateChatCounter(); // 500자를 넘으면 여기서 안내한다.
}

chatInput.addEventListener("input", () => {
  chatInputMessage.hidden = true;
  updateChatCounter();
});
// Ctrl+Enter(맥은 Cmd+Enter)로도 분석할 수 있다.
chatInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && !chatAnalyzeButton.disabled) {
    event.preventDefault();
    void analyzeChat();
  }
});
chatAnalyzeButton.addEventListener("click", () => void analyzeChat());
chatPasteButton.addEventListener("click", () => void pasteFromClipboard());
chatClearButton.addEventListener("click", () => {
  chatInput.value = "";
  chatInputMessage.hidden = true;
  resetChatOutput();
  updateChatCounter();
  chatInput.focus();
});

updateChatCounter();

// ---------------------------------------------------------------------------
// 이미지 분석
// ---------------------------------------------------------------------------
const imageInput = $("image-input");
const imageDropzone = $("image-dropzone");
const imagePreview = $("image-preview");
const imagePreviewImg = $("image-preview-img");
const imageFileName = $("image-file-name");
const imageFileSize = $("image-file-size");
const imageRemoveButton = $("image-remove");
const imageError = $("image-error");
const imageAnalyzeButton = $("image-analyze");
const imageStatus = $("image-status");
const imageAnalysisError = $("image-analysis-error");
const imagePlaceholder = $("image-placeholder");
const imageResult = $("image-result");
const imageLevel = $("image-level");
const imageLevelNote = $("image-level-note");
const imageObservationSection = $("image-observation-section");
const imageObservationList = $("image-observation-list");
const imageExplanation = $("image-explanation");
const imageRecommendation = $("image-recommendation");

// 의심 수준은 검증된 확률이 아니므로, 각 수준이 무엇을 뜻하지 않는지 함께 안내한다.
// LOW도 실제 촬영이나 거래 안전을 확인한 결과가 아니다.
const IMAGE_LEVELS = {
  LOW: {
    label: "의심 정황 적음",
    className: "safe",
    note: "뚜렷한 AI 생성 의심 정황은 확인되지 않았습니다. 다만 실제 촬영 여부를 보장하지는 않습니다.",
  },
  MEDIUM: {
    label: "일부 의심 정황",
    className: "caution",
    note: "AI 생성이 의심되는 부분이 일부 보입니다. 촬영 환경이나 화질의 영향일 가능성도 있습니다.",
  },
  HIGH: {
    label: "의심 정황 뚜렷함",
    className: "danger",
    note: "AI 생성이 의심되는 특징이 여러 부분에서 보입니다. 다만 생성 여부를 확정할 수는 없습니다.",
  },
  UNCERTAIN: {
    label: "판단 어려움",
    className: "uncertain",
    note: "현재 이미지에서는 AI 생성 여부를 판단할 근거가 충분하지 않습니다.",
  },
};

let previewUrl = null;
let selectedImage = null; // /analyze-image로 보낼 파일
let imageLoading = false;

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) {
    return `${Math.max(1, Math.round(bytes / 1024))}KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)}MB`;
}

function validateImage(file) {
  if (!ALLOWED_IMAGE_TYPES.includes(file.type)) {
    return "JPG, PNG, WEBP 형식의 이미지만 업로드할 수 있습니다.";
  }
  if (file.size > MAX_IMAGE_BYTES) {
    return `이미지 크기가 너무 큽니다. 5MB 이하의 이미지를 선택해 주세요. (선택한 파일: ${formatBytes(file.size)})`;
  }
  if (file.size === 0) {
    return "빈 파일입니다. 다른 이미지를 선택해 주세요.";
  }
  return null;
}

function resetImageOutput() {
  imageAnalysisError.hidden = true;
  imageResult.hidden = true;
  imageStatus.textContent = "";
  imagePlaceholder.hidden = false;
}

function updateImageAnalyzeButton() {
  imageAnalyzeButton.disabled = imageLoading || selectedImage === null;
}

function clearImage() {
  if (previewUrl !== null) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }
  selectedImage = null;
  imageInput.value = "";
  imagePreviewImg.removeAttribute("src");
  imagePreview.hidden = true;
  imageDropzone.hidden = false;
  resetImageOutput();
  updateImageAnalyzeButton();
}

function selectImage(file) {
  if (imageLoading) {
    return;
  }
  imageError.hidden = true;
  const problem = validateImage(file);
  if (problem !== null) {
    clearImage();
    imageError.textContent = problem;
    imageError.hidden = false;
    return;
  }

  clearImage();
  selectedImage = file;
  previewUrl = URL.createObjectURL(file);
  imagePreviewImg.src = previewUrl;
  imageFileName.textContent = file.name;
  imageFileName.title = file.name;
  imageFileSize.textContent = formatBytes(file.size);
  imageDropzone.hidden = true;
  imagePreview.hidden = false;
  updateImageAnalyzeButton();
}

function setImageLoading(loading) {
  imageLoading = loading;
  imageAnalyzeButton.classList.toggle("loading", loading);
  imageAnalyzeButton.querySelector(".btn-label").textContent = loading ? "분석 중..." : "이미지 분석하기";
  imageRemoveButton.disabled = loading;
  imageInput.disabled = loading;
  updateImageAnalyzeButton();
}

// 파일이나 Blob을 base64 문자열(data URL의 쉼표 뒤 부분)로 읽는다.
function readAsBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",", 2)[1] ?? "");
    reader.onerror = () => reject(new Error("이미지 파일을 읽을 수 없습니다. 다른 이미지를 선택해 주세요."));
    reader.readAsDataURL(file);
  });
}

// 분석 요청에 보낼 이미지를 준비한다. 긴 변이 MAX_IMAGE_SIDE보다 크면 비율을 유지해 줄이고 JPEG로 바꾼다.
// - 회전: createImageBitmap이 사진의 EXIF 방향을 반영해 그리므로, 변환 결과는 화면에 보이는 방향과 같다.
// - 투명도: JPEG는 투명도를 지원하지 않으므로 투명한 부분은 흰색으로 채운다.
// 줄일 필요가 없거나 브라우저가 변환하지 못하면 원본을 그대로 보낸다. (형식과 크기는 서버에서 다시 검증한다)
async function prepareImageForUpload(file) {
  const original = async () => ({ mimeType: file.type, data: await readAsBase64(file) });

  let bitmap;
  try {
    bitmap = await createImageBitmap(file);
  } catch {
    return original();
  }
  try {
    const longSide = Math.max(bitmap.width, bitmap.height);
    if (longSide <= MAX_IMAGE_SIDE) {
      return original();
    }
    const scale = MAX_IMAGE_SIDE / longSide;
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(bitmap.width * scale);
    canvas.height = Math.round(bitmap.height * scale);
    const context = canvas.getContext("2d");
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);

    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
    if (blob === null) {
      return original();
    }
    return { mimeType: "image/jpeg", data: await readAsBase64(blob) };
  } finally {
    bitmap.close();
  }
}

function showImageResult(result) {
  const level = IMAGE_LEVELS[result.suspicionLevel];
  imageLevel.textContent = level?.label ?? result.suspicionLevel;
  imageLevelNote.textContent = level?.note ?? "";

  imageResult.classList.remove("safe", "caution", "danger", "uncertain");
  if (level !== undefined) {
    imageResult.classList.add(level.className);
  }

  const observations = Array.isArray(result.observations) ? result.observations : [];
  imageObservationSection.hidden = observations.length === 0;
  imageObservationList.replaceChildren(...observations.map((text) => createTextElement("li", "", text)));

  imageExplanation.textContent = result.explanation;
  imageRecommendation.textContent = result.recommendation;
  imagePlaceholder.hidden = true;
  imageResult.hidden = false;
}

async function analyzeImage() {
  if (imageLoading || selectedImage === null) {
    return;
  }
  resetImageOutput();
  setImageLoading(true);
  imagePlaceholder.hidden = true;
  imageStatus.textContent = LOADING_MESSAGE;
  try {
    const image = await prepareImageForUpload(selectedImage);
    showImageResult(await requestJson("/analyze-image", image, IMAGE_REQUEST_TIMEOUT_MS));
    imageResult.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (error) {
    // 실패하면 결과 카드는 숨긴 채 오류만 보여 준다.
    imageAnalysisError.textContent = error instanceof Error ? error.message : "알 수 없는 오류가 발생했습니다.";
    imageAnalysisError.hidden = false;
    imagePlaceholder.hidden = false;
  } finally {
    imageStatus.textContent = "";
    setImageLoading(false);
  }
}

// 브라우저가 형식을 알면서도 디코딩하지 못하는 파일(손상된 이미지 등)
imagePreviewImg.addEventListener("error", () => {
  if (selectedImage === null) {
    return;
  }
  clearImage();
  imageError.textContent = "이미지를 불러올 수 없습니다. 손상되지 않은 다른 이미지를 선택해 주세요.";
  imageError.hidden = false;
});

imageInput.addEventListener("change", () => {
  const file = imageInput.files?.[0];
  if (file !== undefined) {
    selectImage(file);
  }
});

imageRemoveButton.addEventListener("click", () => {
  clearImage();
  imageError.hidden = true;
  imageInput.click();
});

imageAnalyzeButton.addEventListener("click", () => void analyzeImage());

imageDropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  imageDropzone.classList.add("dragover");
});
imageDropzone.addEventListener("dragleave", () => {
  imageDropzone.classList.remove("dragover");
});
imageDropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  imageDropzone.classList.remove("dragover");
  const file = event.dataTransfer?.files?.[0];
  if (file !== undefined) {
    selectImage(file);
  }
});

// 드롭 영역 밖에 파일을 놓았을 때 브라우저가 파일을 열어 페이지를 벗어나지 않게 한다.
window.addEventListener("dragover", (event) => event.preventDefault());
window.addEventListener("drop", (event) => event.preventDefault());

updateImageAnalyzeButton();
