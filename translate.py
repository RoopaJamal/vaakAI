# ══════════════════════════════════════════════════════════
# translate.py — Use your trained model to translate
# ══════════════════════════════════════════════════════════

import torch
import sentencepiece as spm
from model import create_model

LANG_TAGS = {
    'English': '<2en>', 'Tamil': '<2ta>',
    'Hindi': '<2hi>', 'Malayalam': '<2ml>', 'Kannada': '<2kn>'
}

def load_model(checkpoint_path, vocab_size, device):
    model = create_model(vocab_size, device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    return model

def translate(text, source_lang, target_lang, model, sp, device, max_len=100):
    """Translate a sentence using the trained model."""
    
    tag = LANG_TAGS[target_lang]
    tagged_input = f"{tag} {text}"
    
    # Tokenize input
    src_ids = sp.encode(tagged_input, out_type=int)
    src_tensor = torch.tensor(src_ids).unsqueeze(0).to(device)  # [1, src_len]
    
    with torch.no_grad():
        encoder_outputs, hidden, cell = model.encoder(src_tensor)
    
    # Start decoding with <bos> token (ID = 2)
    dec_input = torch.tensor([2]).to(device)
    translated_ids = []
    
    for _ in range(max_len):
        with torch.no_grad():
            prediction, hidden, cell = model.decoder(dec_input, hidden, cell, encoder_outputs)
        
        # Pick most likely next token
        next_token = prediction.argmax(dim=1)
        token_id = next_token.item()
        
        # Stop at <eos> token (ID = 3)
        if token_id == 3:
            break
        
        translated_ids.append(token_id)
        dec_input = next_token
    
    # Decode IDs back to text
    translation = sp.decode(translated_ids)
    return translation


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    sp = spm.SentencePieceProcessor()
    sp.load("vaakAI_vocab.model")
    
    model = load_model("checkpoints/best_model.pt", sp.get_piece_size(), device)
    
    # Test translations
    tests = [
        ("Good morning", "English", "Tamil"),
        ("Water is essential for life", "English", "Hindi"),
        ("நான் இந்தியாவை நேசிக்கிறேன்", "Tamil", "English"),
    ]
    
    print("\n── Translation Results ──")
    for text, src, tgt in tests:
        result = translate(text, src, tgt, model, sp, device)
        print(f"[{src}] {text}")
        print(f"[{tgt}] {result}\n")
