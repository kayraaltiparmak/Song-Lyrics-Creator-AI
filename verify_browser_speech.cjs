const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
function setup(supported = true) {
  const elements = {};
  for (const id of ["voice","voiceNote","speak","stop","poem"]) {
    elements[id] = {
      value:"", dataset:{}, disabled:false, textContent:"ekrandaki metin",
      handlers:{}, options:[],
      addEventListener(name, cb) { this.handlers[name] = cb; },
      append(option) { this.options.push(option); },
      replaceChildren() { this.options = []; }
    };
  }
  const state = {voices:[], cancelled:0, spoken:[], messages:[], events:{}};
  const synth = {
    getVoices:()=>state.voices,
    cancel:()=>state.cancelled++,
    speak:u=>state.spoken.push(u),
    addEventListener:(name, cb)=>state.events[name]=cb
  };
  const window = {addEventListener(){}};
  if (supported) {
    window.speechSynthesis = synth;
    window.SpeechSynthesisUtterance = function(text) { this.text = text; };
  }
  const context = vm.createContext({
    window, SpeechSynthesisUtterance:window.SpeechSynthesisUtterance,
    document:{createElement:()=>({dataset:{}})},
    $:id=>elements[id], controls(){}, feedback:message=>state.messages.push(message)
  });
  vm.runInContext(fs.readFileSync("web/speech.js","utf8") + "\nthis.api = browserSpeech;", context);
  context.api.init();
  return {api:context.api, state, elements};
}
const t = setup();
assert.equal(t.api.canRead(),false);
t.state.voices = [
  {name:"English",lang:"en-US",voiceURI:"en"},
  {name:"Türkçe ses",lang:"tr-TR",voiceURI:"tr"}
];
t.state.events.voiceschanged();
assert.equal(t.elements.voice.options[0].textContent,"Türkçe ses · tr-TR");
assert.equal(t.api.canRead(),true);
t.elements.speak.handlers.click();
assert.equal(t.state.spoken[0].text,"ekrandaki metin");
assert.equal(t.state.spoken[0].lang,"tr-TR");
assert.equal(t.state.spoken[0].voice.voiceURI,"tr");
assert.equal(t.elements.stop.disabled,false);
const old = t.state.spoken[0];
t.elements.speak.handlers.click();
assert.equal(t.state.cancelled,2);
old.onend();
assert.equal(t.elements.stop.disabled,false);
t.elements.stop.handlers.click();
assert.equal(t.elements.stop.disabled,true);
t.state.voices = [{name:"English",lang:"en-US",voiceURI:"en"}];
t.state.events.voiceschanged();
assert.equal(t.api.canRead(),false);
t.elements.speak.handlers.click();
assert.match(t.state.messages.at(-1),/Türkçe ses bulunamadı/);
const unsupported=setup(false);
assert.match(unsupported.elements.voiceNote.textContent,/desteklemiyor/);
assert.equal(unsupported.api.canRead(),false);
console.log("OK: late voice list, Turkish priority, exact text, selected voice, cancellation, stale events, stop, missing Turkish, unsupported browser.");
