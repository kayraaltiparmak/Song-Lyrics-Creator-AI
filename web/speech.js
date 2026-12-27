/* Sesli okuma tamamen tarayıcıda yapılır. Sesler işletim sistemine bağlıdır. */
const browserSpeech = (() => {
  const supported = "speechSynthesis" in window && "SpeechSynthesisUtterance" in window;
  let voices = [], current = null;

  function canRead() {
    return supported && voices.some(voice => /^tr(?:[-_]|$)/i.test(voice.lang));
  }

  function loadVoices() {
    if (!supported) {
      $("voiceNote").textContent = "Bu tarayıcı sesli okumayı desteklemiyor.";
      $("voice").disabled = true;
      controls();
      return;
    }
    voices = window.speechSynthesis.getVoices().slice().sort((a, b) =>
      Number(/^tr(?:[-_]|$)/i.test(b.lang)) - Number(/^tr(?:[-_]|$)/i.test(a.lang))
      || a.name.localeCompare(b.name));
    $("voice").replaceChildren();
    voices.forEach((voice, index) => {
      const option = document.createElement("option");
      option.value = String(index);
      option.textContent = voice.name + " · " + voice.lang;
      option.dataset.uri = voice.voiceURI;
      $("voice").append(option);
    });
    const oldUri = $("voice").dataset.selectedUri;
    let selected = voices.findIndex(voice => voice.voiceURI === oldUri);
    if (selected < 0) selected = voices.findIndex(voice => /^tr(?:[-_]|$)/i.test(voice.lang));
    $("voice").value = selected < 0 ? "" : String(selected);
    $("voice").disabled = voices.length === 0;
    $("voiceNote").textContent = canRead()
      ? "Sesler tarayıcıdan gelir. İstediğin Türkçe sesi seçebilirsin."
      : voices.length
        ? "Türkçe ses bulunamadı. Sistemine Türkçe konuşma sesi ekleyip sayfayı yenile."
        : "Ses listesi henüz boş. Türkçe konuşma sesi yüklü olduğundan emin ol.";
    controls();
  }

  function stop(message = false) {
    current = null; // Eski okumanın gecikmiş olayları yeni durumu değiştirmesin.
    if (supported) window.speechSynthesis.cancel();
    $("stop").disabled = true;
    if (message) feedback("Sesli okuma durduruldu.");
  }

  function read() {
    stop();
    if (!supported) return feedback("Bu tarayıcı sesli okumayı desteklemiyor.");
    if (!canRead()) return feedback("Türkçe ses bulunamadı. Sistemine Türkçe konuşma sesi ekle.");
    const voice = voices[Number($("voice").value)];
    if (!voice || !/^tr(?:[-_]|$)/i.test(voice.lang)) {
      return feedback("Ses listesinden Türkçe bir ses seç.");
    }
    const text = $("poem").textContent;
    if (!text.trim()) return feedback("Önce bir kıta üret.");
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = "tr-TR";
    utterance.voice = voice;
    utterance.rate = 0.95;
    utterance.pitch = 1;
    utterance.onstart = () => {
      if (current === utterance) feedback("Sesli okunuyor…");
    };
    utterance.onend = () => {
      if (current !== utterance) return;
      current = null;
      $("stop").disabled = true;
      feedback("Sesli okuma tamamlandı.");
    };
    utterance.onerror = event => {
      if (current !== utterance) return;
      current = null;
      $("stop").disabled = true;
      feedback("Sesli okuma başlatılamadı. Başka bir Türkçe ses deneyin.");
    };
    current = utterance;
    $("stop").disabled = false;
    feedback("Sesli okuma başlatılıyor…");
    window.speechSynthesis.speak(utterance);
  }

  function init() {
    $("speak").addEventListener("click", read);
    $("stop").addEventListener("click", () => stop(true));
    $("voice").addEventListener("change", () => {
      stop();
      $("voice").dataset.selectedUri = voices[Number($("voice").value)]?.voiceURI || "";
    });
    if (supported) window.speechSynthesis.addEventListener("voiceschanged", loadVoices);
    window.addEventListener("pagehide", () => stop());
    loadVoices();
  }
  return {init, stop, canRead};
})();

