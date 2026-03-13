# ══════════════════════════════════════════════════════════
# preprocess.py — Clean and prepare your translation data
# ══════════════════════════════════════════════════════════

import re
import unicodedata

# ──────────────────────────────────
# STEP 1: Text Cleaning Functions
# ──────────────────────────────────

def clean_text(text):
    """
    Clean a single line of text.
    
    Why? Raw web-crawled data contains:
    - Extra spaces, tabs, newlines
    - HTML tags like <b>, <br>
    - URLs like http://example.com
    - Special characters that confuse the model
    """
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Normalize unicode (important for Indian scripts!)
    # NFC normalization ensures characters are in standard form
    text = unicodedata.normalize('NFC', text)
    
    # Convert to lowercase (English only — don't lowercase Indian scripts)
    text = text.strip()
    
    return text


def is_valid_pair(src_line, tgt_line, src_lang='en'):
    """
    Filter out bad sentence pairs.
    
    Why? Parallel corpora have noisy pairs like:
    - One side is empty
    - Sentences are too short or too long
    - The pair looks like it's the same language (alignment error)
    """
    src = src_line.strip()
    tgt = tgt_line.strip()
    
    # Remove if either side is empty
    if not src or not tgt:
        return False
    
    # Remove if too short (less than 3 words)
    if len(src.split()) < 3 or len(tgt.split()) < 3:
        return False
    
    # Remove if too long (more than 100 words — hard to train on)
    if len(src.split()) > 100 or len(tgt.split()) > 100:
        return False
    
    # Remove if source and target are identical (alignment error)
    if src == tgt:
        return False
    
    return True


# ──────────────────────────────────
# STEP 2: Process a language pair
# ──────────────────────────────────

def process_language_pair(src_file, tgt_file, output_file, max_sentences=100000):
    """
    Read raw parallel files, clean them, and save the good ones.
    
    Parameters:
        src_file: path to source language file (e.g., en-ta.en)
        tgt_file: path to target language file (e.g., en-ta.ta)
        output_file: where to save cleaned pairs
        max_sentences: how many to keep (more = better but slower training)
    """
    
    good_pairs = []
    total = 0
    kept = 0
    
    print(f"Processing: {src_file} ↔ {tgt_file}")
    
    with open(src_file, 'r', encoding='utf-8') as sf, \
         open(tgt_file, 'r', encoding='utf-8') as tf:
        
        for src_line, tgt_line in zip(sf, tf):
            total += 1
            
            # Clean both lines
            src_clean = clean_text(src_line)
            tgt_clean = clean_text(tgt_line)
            
            # Only keep valid pairs
            if is_valid_pair(src_clean, tgt_clean):
                good_pairs.append((src_clean, tgt_clean))
                kept += 1
            
            # Stop when we have enough
            if kept >= max_sentences:
                break
    
    # Save cleaned pairs to output file
    # Format: source|||target  (three pipes as separator)
    with open(output_file, 'w', encoding='utf-8') as out:
        for src, tgt in good_pairs:
            out.write(f"{src}|||{tgt}\n")
    
    print(f"  Total read: {total}")
    print(f"  Good pairs kept: {kept}")
    print(f"  Saved to: {output_file}\n")
    
    return good_pairs


# ──────────────────────────────────
# STEP 3: Add language tags
# ──────────────────────────────────

def add_language_tags(pairs, src_lang_tag, tgt_lang_tag):
    """
    Add language tags to each sentence.
    
    WHY THIS IS IMPORTANT:
    Since we're building ONE model for ALL 5 languages,
    the model needs to know which language to translate TO.
    We do this by adding a special tag at the start of the input.
    
    Example:
    Input:  "<2ta> Good morning"   (tag says: translate to Tamil)
    Output: "காலை வணக்கம்"
    
    Input:  "<2hi> Good morning"   (tag says: translate to Hindi)
    Output: "सुप्रभात"
    
    Same source sentence, different output depending on the tag!
    This is how one model handles all language pairs.
    """
    tagged_pairs = []
    for src, tgt in pairs:
        # Add target language tag to source
        tagged_src = f"{tgt_lang_tag} {src}"
        tagged_pairs.append((tagged_src, tgt))
    return tagged_pairs


# ──────────────────────────────────
# STEP 4: Run everything
# ──────────────────────────────────

if __name__ == "__main__":
    import os
    os.makedirs("data/clean", exist_ok=True)
    
    # Language tags
    lang_tags = {
        'en': '<2en>', 'ta': '<2ta>',
        'hi': '<2hi>', 'ml': '<2ml>', 'kn': '<2kn>'
    }
    
    # Define all language pairs to process
    pairs_config = [
        ('data/en-ta.en', 'data/en-ta.ta', 'en', 'ta'),
        ('data/en-hi.en', 'data/en-hi.hi', 'en', 'hi'),
        ('data/en-ml.en', 'data/en-ml.ml', 'en', 'ml'),
        ('data/en-kn.en', 'data/en-kn.kn', 'en', 'kn'),
    ]
    
    all_tagged_pairs = []
    
    for src_file, tgt_file, src_lang, tgt_lang in pairs_config:
        # Clean the raw data
        pairs = process_language_pair(
            src_file, tgt_file,
            f"data/clean/{src_lang}-{tgt_lang}.txt",
            max_sentences=100000
        )
        
        # en → tgt direction
        tagged = add_language_tags(pairs, src_lang, lang_tags[tgt_lang])
        all_tagged_pairs.extend(tagged)
        
        # tgt → en direction (reverse — doubles your training data!)
        reversed_pairs = [(tgt, src) for src, tgt in pairs]
        tagged_reverse = add_language_tags(reversed_pairs, tgt_lang, lang_tags['en'])
        all_tagged_pairs.extend(tagged_reverse)
    
    print(f"\nTotal training pairs: {len(all_tagged_pairs)}")
    
    # Save the final combined dataset
    with open("data/clean/all_pairs.txt", 'w', encoding='utf-8') as f:
        for src, tgt in all_tagged_pairs:
            f.write(f"{src}|||{tgt}\n")
    
    print("Done! All data saved to data/clean/all_pairs.txt")