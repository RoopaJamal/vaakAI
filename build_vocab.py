# ══════════════════════════════════════════════════════════
# build_vocab.py — Build vocabulary using BPE tokenization
# ══════════════════════════════════════════════════════════

# Install first: pip install sentencepiece
import sentencepiece as spm
import os

def build_shared_vocabulary(data_file, vocab_size=16000, model_prefix="vaakAI_vocab"):
    """
    Train a shared BPE vocabulary across ALL 5 languages.
    
    WHY SHARED?
    If Tamil uses token 5432 for a common suffix "கள்",
    and that same byte sequence appears in Kannada,
    they share the same token ID.
    This helps the model learn cross-language patterns.
    
    vocab_size=16000: 16,000 unique tokens covers all 5 languages well.
    Larger = more precise but slower. 16K is a good balance.
    """
    
    print("Building shared BPE vocabulary...")
    print(f"Vocabulary size: {vocab_size}")
    
    # Extract just the source sentences for vocabulary training
    # (We train vocab on all text — source and target combined)
    temp_file = "data/all_text_for_vocab.txt"
    
    with open(data_file, 'r', encoding='utf-8') as f, \
         open(temp_file, 'w', encoding='utf-8') as out:
        for line in f:
            if '|||' in line:
                src, tgt = line.strip().split('|||', 1)
                out.write(src + '\n')
                out.write(tgt + '\n')
    
    # Train the SentencePiece BPE model
    spm.SentencePieceTrainer.train(
        input=temp_file,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        character_coverage=0.9995,   # Cover 99.95% of all characters
        model_type='bpe',            # Byte Pair Encoding
        pad_id=0,                    # Token ID for padding
        unk_id=1,                    # Token ID for unknown words
        bos_id=2,                    # Token ID for beginning of sentence
        eos_id=3,                    # Token ID for end of sentence
        user_defined_symbols=[       # Our language tags get their own token IDs
            '<2en>', '<2ta>', '<2hi>', '<2ml>', '<2kn>'
        ]
    )
    
    print(f"Vocabulary saved: {model_prefix}.model and {model_prefix}.vocab")
    return model_prefix + ".model"


def test_tokenizer(model_file):
    """
    Test that the tokenizer works correctly.
    """
    sp = spm.SentencePieceProcessor()
    sp.load(model_file)
    
    test_sentences = [
        "<2ta> Good morning, how are you?",
        "<2en> காலை வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?",
        "<2hi> Water is essential for life",
        "<2en> हिंदी बहुत सुंदर भाषा है",
    ]
    
    print("\nTokenizer Test:")
    print("=" * 60)
    for sentence in test_sentences:
        tokens = sp.encode(sentence, out_type=str)     # Get text tokens
        ids    = sp.encode(sentence, out_type=int)     # Get number IDs
        print(f"Input:  {sentence}")
        print(f"Tokens: {tokens}")
        print(f"IDs:    {ids}")
        decoded = sp.decode(ids)
        print(f"Decoded:{decoded}")
        print("-" * 60)


if __name__ == "__main__":
    model_file = build_shared_vocabulary(
        data_file="data/clean/all_pairs.txt",
        vocab_size=16000
    )
    test_tokenizer(model_file)
    print("\nVocabulary building complete!")