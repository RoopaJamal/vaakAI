# ══════════════════════════════════════════════════════════
# split_data.py — Split data into Train / Validation / Test
# ══════════════════════════════════════════════════════════

import random
import os

def split_dataset(input_file, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    """
    Split your data into three sets:
    
    TRAIN SET (80%) — Model learns from this
    VALIDATION SET (10%) — Check performance during training
                           (like a practice exam while studying)
    TEST SET (10%) — Final evaluation AFTER training is complete
                     (like the real exam — model never sees this during training)
    
    WHY SEPARATE TEST SET?
    If you evaluate on training data, you're asking:
    "Do you remember what I taught you?"
    That's memorization, not learning.
    Test set asks: "Can you handle NEW sentences you've never seen?"
    """
    
    print(f"Loading data from {input_file}...")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        all_pairs = f.readlines()
    
    total = len(all_pairs)
    print(f"Total pairs: {total}")
    
    # Shuffle randomly (important! don't want all Tamil first, then Hindi, etc.)
    random.seed(42)   # Fixed seed = reproducible results (important for academic projects)
    random.shuffle(all_pairs)
    
    # Calculate split sizes
    train_end = int(total * train_ratio)
    val_end   = int(total * (train_ratio + val_ratio))
    
    train_data = all_pairs[:train_end]
    val_data   = all_pairs[train_end:val_end]
    test_data  = all_pairs[val_end:]
    
    print(f"  Train: {len(train_data)} pairs ({train_ratio*100:.0f}%)")
    print(f"  Val:   {len(val_data)} pairs ({val_ratio*100:.0f}%)")
    print(f"  Test:  {len(test_data)} pairs ({test_ratio*100:.0f}%)")
    
    # Save splits
    os.makedirs("data/splits", exist_ok=True)
    
    for name, data in [("train", train_data), ("val", val_data), ("test", test_data)]:
        path = f"data/splits/{name}.txt"
        with open(path, 'w', encoding='utf-8') as f:
            f.writelines(data)
        print(f"  Saved: {path}")
    
    return len(train_data), len(val_data), len(test_data)


if __name__ == "__main__":
    split_dataset("data/clean/all_pairs.txt")
    print("\nData splitting complete!")