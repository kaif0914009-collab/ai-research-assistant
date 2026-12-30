async function uploadPdf() {
  const fileInput = document.getElementById("pdfInput");
  const statusEl = document.getElementById("uploadStatus");
  if (!fileInput.files.length) {
    statusEl.textContent = "Please choose a PDF file first.";
    return;
  }
  const formData = new FormData();
  formData.append("file", fileInput.files[0]);
  statusEl.textContent = "Uploading and indexing...";
  const res = await fetch("/upload", { method: "POST", body: formData });
  const data = await res.json();
  if (!res.ok) {
    statusEl.textContent = "Error: " + (data.detail || "Upload failed");
    return;
  }
  const sourcesText = Array.isArray(data.sources) && data.sources.length
    ? ` | Indexed files: ${data.sources.join(", ")}`
    : "";
  statusEl.textContent = `Indexed "${data.filename}" (${data.chunks_indexed} chunks, total ${data.total_chunks})${sourcesText}.`;
}

async function askQuestion() {
  const qInput = document.getElementById("questionInput");
  const answerBox = document.getElementById("answerBox");
  const citationsBox = document.getElementById("citationsBox");
  const question = qInput.value.trim();
  if (!question) return;

  answerBox.textContent = "Searching...";
  citationsBox.innerHTML = "";
  const formData = new FormData();
  formData.append("question", question);

  const res = await fetch("/ask", { method: "POST", body: formData });
  const data = await res.json();
  if (!res.ok) {
    answerBox.textContent = "Error: " + (data.detail || "Request failed");
    return;
  }
  answerBox.textContent = data.answer;
  citationsBox.innerHTML = (data.citations || [])
    .map(c => `<div class="cite"><b>${c.source}</b> — Page ${c.page} (score: ${c.score})<br/>${c.excerpt}</div>`)
    .join("");
}

async function compareDocs() {
  const cInput = document.getElementById("compareInput");
  const compareBox = document.getElementById("compareBox");
  const compareCitationsBox = document.getElementById("compareCitationsBox");
  const question = cInput.value.trim();
  if (!question) return;

  compareBox.textContent = "Comparing documents...";
  compareCitationsBox.innerHTML = "";
  const formData = new FormData();
  formData.append("question", question);

  const res = await fetch("/compare", { method: "POST", body: formData });
  const data = await res.json();
  if (!res.ok) {
    compareBox.textContent = "Error: " + (data.detail || "Comparison failed");
    return;
  }
  compareBox.textContent = data.answer;
  compareCitationsBox.innerHTML = (data.citations || [])
    .map(c => `<div class="cite"><b>${c.source}</b> — Page ${c.page} (score: ${c.score})<br/>${c.excerpt}</div>`)
    .join("");
}

const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognition = null;

if (SpeechRecognition) {
  recognition = new SpeechRecognition();
  recognition.lang = "en-IN";
  recognition.interimResults = false;
  recognition.maxAlternatives = 1;

  recognition.onresult = (event) => {
    const transcript = event.results[0][0].transcript;
    document.getElementById("questionInput").value = transcript;
    document.getElementById("voiceStatus").textContent = `Heard: "${transcript}"`;
    if (transcript.trim()) {
      askQuestion();
    }
  };

  recognition.onerror = (event) => {
    document.getElementById("voiceStatus").textContent = `Voice error: ${event.error}`;
  };

  recognition.onend = () => {
    const statusEl = document.getElementById("voiceStatus");
    if (statusEl.textContent.startsWith("Listening")) {
      statusEl.textContent = "";
    }
  };
} else {
  window.addEventListener("DOMContentLoaded", () => {
    const micBtn = document.getElementById("micBtn");
    if (micBtn) micBtn.disabled = true;
    document.getElementById("voiceStatus").textContent = "Voice input needs Chrome or Edge.";
  });
}

function startVoiceInput() {
  const statusEl = document.getElementById("voiceStatus");
  if (!recognition) {
    statusEl.textContent = "Voice input is not supported in this browser.";
    return;
  }
  try {
    statusEl.textContent = "Listening... speak your question.";
    recognition.start();
  } catch (err) {
    statusEl.textContent = "Microphone is already listening.";
  }
}