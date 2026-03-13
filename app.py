# ============================================================
# VaakAI — Flask Backend
# Day 11: API server that handles translation requests
# ============================================================

# --- IMPORTS ---
# Flask: the web server framework (like Spring Boot in Java)
from flask import Flask, request, jsonify

# CORS: allows our React app (port 3000) to call this server (port 5000)
# Without this, browsers will BLOCK the request (security feature)
from flask_cors import CORS

# os: built-in Python library — used to check if files exist
import os

# base64: converts audio file bytes → text string (so we can send audio inside JSON)
import base64

# io: lets us work with files in memory (no need to save to disk)
import io

# gTTS: Google Text-to-Speech — converts text → mp3 audio
from gtts import gTTS

# ============================================================
# APP SETUP
# ============================================================

# Create the Flask app — like creating a Spring Boot Application class
app = Flask(__name__)

# Enable CORS for all routes — allow React frontend to call us
CORS(app)

# ============================================================
# LANGUAGE CODE MAP
# Maps our internal codes → gTTS language codes for audio
# ============================================================
LANG_CODES = {
    "en": "en",   # English
    "ta": "ta",   # Tamil
    "hi": "hi",   # Hindi
    "ml": "ml",   # Malayalam
    "te": "te"    # Telugu
}

# Language tag map — used when calling the real model
LANG_TAGS = {
    "en": "<2en>",
    "ta": "<2ta>",
    "hi": "<2hi>",
    "ml": "<2ml>",
    "te": "<2te>"
}

# ============================================================
# LOAD MODEL (Real Mode)
# We try to load your trained model — if it doesn't exist yet,
# we fall back to mock mode automatically
# ============================================================

model = None  # Start with no model loaded
sp = None     # SentencePiece tokenizer

def load_model():
    """
    Tries to load the trained Seq2Seq model and tokenizer.
    If files don't exist yet, silently uses mock mode.
    """
    global model, sp

    model_path = "checkpoints/best_model.pt"
    vocab_path = "vaakAI_vocab.model"

    # Check if both files exist
    if os.path.exists(model_path) and os.path.exists(vocab_path):
        try:
            import torch
            import sentencepiece as spm
            from model import Seq2Seq  # Your model.py file

            print("✅ Found model files — loading real model...")

            # Load tokenizer
            sp = spm.SentencePieceProcessor()
            sp.load(vocab_path)

            # Load model architecture
            # These must match what you used in train.py
            VOCAB_SIZE = 16000
            EMB_DIM = 256
            HIDDEN_DIM = 512
            N_LAYERS = 2
            DROPOUT = 0.3

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            model = Seq2Seq(VOCAB_SIZE, EMB_DIM, HIDDEN_DIM, N_LAYERS, DROPOUT).to(device)

            # Load saved weights
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()  # Set to evaluation mode (no training)

            print(f"✅ Model loaded successfully on {device}")

        except Exception as e:
            print(f"⚠️  Could not load model: {e}")
            print("⚠️  Running in MOCK MODE — fake translations will be returned")
            model = None
            sp = None
    else:
        print("⚠️  Model files not found — running in MOCK MODE")
        print(f"   Looking for: {model_path}")
        print(f"   Looking for: {vocab_path}")

# Try loading model when server starts
load_model()

# ============================================================
# HELPER FUNCTION: Generate Audio
# Converts translated text → base64 encoded mp3 audio
# ============================================================

def text_to_audio_base64(text, lang_code):
    """
    Takes translated text and language code,
    returns base64 string of the audio.

    Base64 = a way to convert binary files (like audio) into
    plain text so we can send it inside a JSON response.
    """
    try:
        # Create gTTS object — like calling Google Translate's speak button
        tts = gTTS(text=text, lang=lang_code, slow=False)

        # Save audio to memory (not to disk) using BytesIO
        # Think of BytesIO as a file that lives in RAM
        audio_buffer = io.BytesIO()
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)  # Rewind to beginning of the "file"

        # Convert audio bytes → base64 string
        audio_base64 = base64.b64encode(audio_buffer.read()).decode("utf-8")

        return audio_base64

    except Exception as e:
        print(f"⚠️  Audio generation failed: {e}")
        return None  # It's okay — translation will still work, just no audio

# ============================================================
# HELPER FUNCTION: Mock Translate
# Returns fake translation when real model isn't ready
# ============================================================

MOCK_TRANSLATIONS = {
    ("en", "ta"): "வணக்கம்",
    ("en", "hi"): "नमस्ते",
    ("en", "ml"): "ഹലോ",
    ("en", "te"): "హలో",
    ("ta", "en"): "Hello",
    ("ta", "hi"): "नमस्ते",
    ("ta", "ml"): "ഹലോ",
    ("ta", "te"): "హలో",
    ("hi", "en"): "Hello",
    ("hi", "ta"): "வணக்கம்",
    ("hi", "ml"): "ഹലോ",
    ("hi", "te"): "హలో",
    ("ml", "en"): "Hello",
    ("ml", "ta"): "வணக்கம்",
    ("ml", "hi"): "नमस्ते",
    ("ml", "te"): "హలో",
    ("te", "en"): "Hello",
    ("te", "ta"): "வணக்கம்",
    ("te", "hi"): "नमस्ते",
    ("te", "ml"): "ഹലോ",
}

def mock_translate(text, src_lang, tgt_lang):
    key = (src_lang, tgt_lang)
    if key in MOCK_TRANSLATIONS:
        return MOCK_TRANSLATIONS[key]
    return text  # If no mock available, return original text
# ============================================================
# HELPER FUNCTION: Real Translate
# Uses your trained Seq2Seq model
# ============================================================

def real_translate(text, src_lang, tgt_lang):
    """
    Uses the trained model to translate text.
    Called only when model is loaded successfully.
    """
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Add language tag to input — tells model which language to output
    tag = LANG_TAGS[tgt_lang]
    tagged_input = f"{tag} {text}"

    # Tokenize input text → list of numbers
    tokens = sp.encode(tagged_input, out_type=int)

    # Convert to tensor (PyTorch's version of an array)
    src_tensor = torch.tensor(tokens).unsqueeze(0).to(device)  # Shape: [1, seq_len]

    with torch.no_grad():  # Don't calculate gradients (saves memory, speeds up)
        output = model(src_tensor, src_tensor, teacher_forcing_ratio=0)

    # Convert output numbers → tokens → text
    output_tokens = output.argmax(dim=-1).squeeze(0).tolist()
    translated = sp.decode(output_tokens)

    return translated

# ============================================================
# ROUTE 1: Health Check
# GET http://localhost:5000/health
# Like a ping — tells you the server is alive
# ============================================================

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "running",
        "model_loaded": model is not None,
        "mode": "real" if model is not None else "mock",
        "supported_languages": list(LANG_CODES.keys())
    })

# ============================================================
# ROUTE 2: Translate
# POST http://localhost:5000/translate
# Main endpoint — does the actual translation
# ============================================================

@app.route("/translate", methods=["POST"])
def translate():
    """
    Expects JSON body:
    {
        "text": "Hello world",
        "src_lang": "en",
        "tgt_lang": "ta"
    }

    Returns JSON:
    {
        "translated_text": "வணக்கம் உலகம்",
        "audio_base64": "...",
        "mode": "real" or "mock"
    }
    """

    # --- Step 1: Get data from request ---
    data = request.get_json()

    # Validate — make sure required fields exist
    if not data:
        return jsonify({"error": "No data received"}), 400

    text = data.get("text", "").strip()
    src_lang = data.get("src_lang", "en")
    tgt_lang = data.get("tgt_lang", "ta")

    # --- Step 2: Check for empty input ---
    if not text:
        return jsonify({"error": "Input text is empty"}), 400

    # --- Step 3: Validate language codes ---
    if src_lang not in LANG_CODES or tgt_lang not in LANG_CODES:
        return jsonify({"error": f"Unsupported language. Use: {list(LANG_CODES.keys())}"}), 400

    # --- Step 4: Translate ---
    try:
        if model is not None:
            # Real model available — use it!
            translated_text = real_translate(text, src_lang, tgt_lang)
            mode = "real"
        else:
            # Mock mode — return fake translation
            translated_text = mock_translate(text, src_lang, tgt_lang)
            mode = "mock"

    except Exception as e:
        return jsonify({"error": f"Translation failed: {str(e)}"}), 500

    # --- Step 5: Generate audio ---
    audio_base64 = text_to_audio_base64(translated_text, LANG_CODES[tgt_lang])

    # --- Step 6: Return response ---
    return jsonify({
        "translated_text": translated_text,
        "audio_base64": audio_base64,
        "src_lang": src_lang,
        "tgt_lang": tgt_lang,
        "mode": mode
    })

# ============================================================
# ROUTE 3: Languages List
# GET http://localhost:5000/languages
# Returns list of supported languages — useful for React dropdowns
# ============================================================

@app.route("/languages", methods=["GET"])
def languages():
    return jsonify({
        "languages": [
            {"code": "en", "name": "English"},
            {"code": "ta", "name": "Tamil"},
            {"code": "hi", "name": "Hindi"},
            {"code": "ml", "name": "Malayalam"},
            {"code": "te", "name": "Telugu"}
        ]
    })

# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":
    # debug=True → auto-restarts server when you save the file
    # Like Spring Boot DevTools hot reload
    app.run(debug=True, host="0.0.0.0", port=5000)