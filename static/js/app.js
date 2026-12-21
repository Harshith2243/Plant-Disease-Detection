const input = document.getElementById("leafInput");
const preview = document.getElementById("preview");
const dropZone = document.getElementById("dropZone");
const analyzeButton = document.getElementById("analyzeButton");
const statusMessage = document.getElementById("statusMessage");
const resultCard = document.getElementById("resultCard");
let selectedFile = null;
let language = "en";

function setLanguage(next) {
  language = next;
  document.documentElement.lang = next;
  document.querySelectorAll("[data-en][data-te]").forEach((node) => {
    node.textContent = node.dataset[next];
  });
  document.getElementById("languageToggle").textContent = next === "en" ? "తెలుగు" : "English";
  if (resultCard.dataset.result) renderResult(JSON.parse(resultCard.dataset.result));
}

document.getElementById("languageToggle").addEventListener("click", () => {
  setLanguage(language === "en" ? "te" : "en");
});

function useFile(file) {
  if (!file) return;
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
    statusMessage.textContent = language === "en" ? "Choose a JPG, PNG, or WEBP image." : "JPG, PNG లేదా WEBP చిత్రాన్ని ఎంచుకోండి.";
    return;
  }
  if (file.size > 8 * 1024 * 1024) {
    statusMessage.textContent = language === "en" ? "Image must be smaller than 8 MB." : "చిత్రం 8 MB కంటే తక్కువగా ఉండాలి.";
    return;
  }
  selectedFile = file;
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  dropZone.querySelector(".upload-icon").hidden = true;
  dropZone.querySelector("strong").textContent = file.name;
  dropZone.querySelector("span:not(.upload-icon)").textContent = language === "en" ? "Image selected" : "చిత్రం ఎంపికైంది";
  analyzeButton.disabled = false;
  statusMessage.textContent = "";
  resultCard.hidden = true;
}
input.addEventListener("change", () => useFile(input.files[0]));
["dragenter", "dragover"].forEach((eventName) => dropZone.addEventListener(eventName, (event) => {
  event.preventDefault(); dropZone.classList.add("dragging");
}));
["dragleave", "drop"].forEach((eventName) => dropZone.addEventListener(eventName, (event) => {
  event.preventDefault(); dropZone.classList.remove("dragging");
}));
dropZone.addEventListener("drop", (event) => useFile(event.dataTransfer.files[0]));

function renderResult(data) {
  resultCard.dataset.result = JSON.stringify(data);
  resultCard.hidden = false;
  document.getElementById("resultTitle").textContent = language === "en" ? data.title : data.title_te;
  document.getElementById("resultDescription").textContent = language === "en" ? data.description : data.description_te;
  document.getElementById("confidenceValue").textContent = data.confidence + "%";
  document.getElementById("resultBadge").textContent = data.uncertain
    ? (language === "en" ? "Uncertain result" : "నిర్ధారణ అవసరం")
    : (language === "en" ? "Prediction available" : "అంచనా ఫలితం");
  const advice = language === "en" ? data.advice : data.advice_te;
  document.getElementById("adviceList").replaceChildren(...advice.map((item) => {
    const li = document.createElement("li"); li.textContent = item; return li;
  }));
  document.getElementById("resultWarning").textContent = data.uncertain
    ? (language === "en" ? "Confidence is below the configured threshold. Please upload a clearer image or ask an expert." : "మోడల్ విశ్వాస స్థాయి తక్కువగా ఉంది. స్పష్టమైన చిత్రాన్ని అప్‌లోడ్ చేయండి లేదా నిపుణుడిని సంప్రదించండి.")
    : "";


  if (data.uncertain) {
    document.getElementById("resultTitle").textContent = language === "en" ? "Not sure" : "ఖచ్చితంగా చెప్పలేము";
    document.getElementById("resultDescription").textContent = "";
    document.getElementById("confidenceValue").textContent = "—";
    document.getElementById("adviceList").replaceChildren();
  }  }

analyzeButton.addEventListener("click", async () => {
  if (!selectedFile) return;
  analyzeButton.disabled = true;
  statusMessage.textContent = language === "en" ? "Analyzing image…" : "చిత్రాన్ని విశ్లేషిస్తోంది…";
  const form = new FormData(); form.append("leaf_image", selectedFile);
  try {
    const response = await fetch("/api/predict", { method: "POST", body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Prediction failed.");
    renderResult(data);
    statusMessage.textContent = language === "en" ? "Analysis complete." : "విశ్లేషణ పూర్తయింది.";
  } catch (error) {
    statusMessage.textContent = error.message;
  } finally {
    analyzeButton.disabled = false;
  }
});
