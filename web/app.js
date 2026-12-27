const $ = id => document.getElementById(id);
let ready = false, generating = false, lastPrefix = "";
function feedback(message) { $("feedback").textContent = message; }
function controls() {
  $("generate").disabled = !ready || generating;
  $("again").disabled = generating;
  $("prefix").disabled = generating;
  $("speak").disabled = generating || !browserSpeech.canRead();
}
async function post(url, payload) {
  const response = await fetch(url, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)});
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "İstek tamamlanamadı.");
  return data;
}
async function checkStatus() {
  try {
    const response = await fetch("/api/status"), data = await response.json();
    ready = data.state === "ready";
    $("modelStatus").textContent = data.message;
    $("dot").classList.toggle("ready", ready);
    controls();
    if (data.state === "loading") setTimeout(checkStatus, 1500);
  } catch {
    $("modelStatus").textContent = "Sunucuya ulaşılamıyor.";
    setTimeout(checkStatus, 3000);
  }
}
async function generate(prefix) {
  prefix = prefix.trim();
  if (!prefix) return feedback("Lütfen bir başlangıç ifadesi yazın.");
  if (prefix.length > 120) return feedback("Başlangıç en fazla 120 karakter olabilir.");
  if (generating) return;
  browserSpeech.stop();
  generating = true; controls(); feedback("Sözler üretiliyor… Bu işlem biraz sürebilir.");
  try {
    const data = await post("/api/generate", {prefix});
    $("poem").textContent = data.text;
    $("poem").hidden = false; $("empty").hidden = true; $("actions").hidden = false;
    lastPrefix = prefix; feedback("Kıtan hazır.");
  } catch (error) { feedback(error.message || "Sunucuyla bağlantı kurulamadı."); }
  finally { generating = false; controls(); }
}
$("form").addEventListener("submit", event => { event.preventDefault(); generate($("prefix").value); });
$("again").addEventListener("click", () => generate(lastPrefix));
$("copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText($("poem").textContent); feedback("Dört dize kopyalandı."); }
  catch { feedback("Kopyalanamadı. Metni seçip kopyalayabilirsiniz."); }
});
browserSpeech.init();
checkStatus();
