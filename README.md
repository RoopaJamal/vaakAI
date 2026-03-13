# 🌐 VaakAI — Multilingual AI Translator

A multilingual neural machine translation system built from scratch using PyTorch.

## 🗣️ Supported Languages
- English ↔ Tamil
- English ↔ Hindi  
- English ↔ Malayalam
- English ↔ Telugu
- And all combinations between them (20 language pairs)

## 🏗️ Architecture
- Sequence-to-Sequence model with Attention mechanism
- Shared multilingual model with language tags
- BPE Tokenization (16,000 vocab size)
- Built entirely from scratch using PyTorch

## 🚀 Tech Stack
| Layer | Technology |
|---|---|
| AI Model | PyTorch (Seq2Seq + Attention) |
| Tokenizer | SentencePiece (BPE) |
| Backend | Flask (Python) |
| Frontend | React + Vite |
| Speech Input | Web Speech API |
| Audio Output | gTTS |
| Deployment | Netlify + Render |

## 📁 Project Structure
```
vaakAI/
├── model.py          ← Seq2Seq model architecture
├── train.py          ← Training loop
├── translate.py      ← Inference
├── preprocess.py     ← Data cleaning
├── build_vocab.py    ← BPE vocabulary builder
├── split_data.py     ← Train/val/test split
├── app.py            ← Flask backend API
└── frontend/         ← React frontend
```

## ⚙️ Setup & Run

### Backend
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

## 👩‍💻 Built by Roopa
Academic project — Neural Machine Translation from scratch.
```

---

## Step 5 — Create `requirements.txt`

Create `C:\Users\roopa\Desktop\Projects\vaakAI\requirements.txt`:
```
torch
torchvision
torchaudio
flask
flask-cors
sentencepiece
gtts
opustools
sacrebleu