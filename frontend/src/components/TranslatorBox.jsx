import { useState } from "react";
import { translateText } from "../api/translate";

const LANGUAGES = [
  { code: "en", name: "English" },
  { code: "ta", name: "Tamil" },
  { code: "hi", name: "Hindi" },
  { code: "ml", name: "Malayalam" },
  { code: "te", name: "Telugu" },
];

function TranslatorBox() {
  const [inputText, setInputText]     = useState("");
  const [outputText, setOutputText]   = useState("");
  const [srcLang, setSrcLang]         = useState("en");
  const [tgtLang, setTgtLang]         = useState("ta");
  const [loading, setLoading]         = useState(false);
  const [error, setError]             = useState("");
  const [mode, setMode]               = useState("");
  const [audioBase64, setAudioBase64] = useState(null);
  const [listening, setListening]     = useState(false);

  const handleSwap = () => {
    setSrcLang(tgtLang);
    setTgtLang(srcLang);
    setInputText(outputText);
    setOutputText("");
  };

  const handleTranslate = async () => {
    if (!inputText.trim()) {
      setError("Please enter some text to translate!");
      return;
    }
    setLoading(true);
    setError("");
    setOutputText("");
    setAudioBase64(null);
    try {
      const result = await translateText(inputText, srcLang, tgtLang);
      setOutputText(result.translated_text);
      setAudioBase64(result.audio_base64);
      setMode(result.mode);
    } catch (err) {
      setError("Translation failed! Is Flask server running on port 5000?");
    } finally {
      setLoading(false);
    }
  };

  const handleMic = () => {
    const SpeechRecognition =
      window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      setError("Your browser doesn't support voice input. Try Chrome!");
      return;
    }
    const recognition = new SpeechRecognition();
    recognition.lang = srcLang === "en" ? "en-US"
                     : srcLang === "ta" ? "ta-IN"
                     : srcLang === "hi" ? "hi-IN"
                     : srcLang === "ml" ? "ml-IN"
                     : "te-IN";
    recognition.onstart  = () => setListening(true);
    recognition.onend    = () => setListening(false);
    recognition.onresult = (e) => setInputText(e.results[0][0].transcript);
    recognition.onerror  = () => {
      setListening(false);
      setError("Mic error — please allow microphone access in browser.");
    };
    recognition.start();
  };

  const handlePlayAudio = () => {
    if (!audioBase64) return;
    const audio = new Audio(`data:audio/mp3;base64,${audioBase64}`);
    audio.play();
  };

  return (
    <div className="translator-container">
      <div className="translator-box">

        <div className="lang-row">
          <select className="lang-select" value={srcLang}
            onChange={(e) => setSrcLang(e.target.value)}>
            {LANGUAGES.map((l) => (
              <option key={l.code} value={l.code}>{l.name}</option>
            ))}
          </select>

          <button className="swap-btn" onClick={handleSwap}>⇄</button>

          <select className="lang-select" value={tgtLang}
            onChange={(e) => setTgtLang(e.target.value)}>
            {LANGUAGES.map((l) => (
              <option key={l.code} value={l.code}>{l.name}</option>
            ))}
          </select>
        </div>

        <div className="text-row">
          <div className="text-box">
            <textarea
              placeholder="Type or speak your text here..."
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
            />
            <button className={`icon-btn ${listening ? "listening" : ""}`}
              onClick={handleMic}>🎤</button>
          </div>

          <div className="text-box">
            <textarea
              placeholder="Translation will appear here..."
              value={outputText}
              readOnly
            />
            {audioBase64 && (
              <button className="icon-btn" onClick={handlePlayAudio}>🔊</button>
            )}
          </div>
        </div>

        <button className="translate-btn" onClick={handleTranslate}
          disabled={loading}>
          {loading ? "Translating..." : "Translate ✨"}
        </button>

        <div className={`status-bar ${error ? "error" : mode === "mock" ? "mock" : "success"}`}>
          {error || (mode === "mock" ? "⚠️ Running in mock mode" : mode === "real" ? "✅ Translated using real model" : "")}
        </div>

      </div>
    </div>
  );
}

export default TranslatorBox;