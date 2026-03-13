# ══════════════════════════════════════════════════════════
# train.py — Train your translation model
# ══════════════════════════════════════════════════════════

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import sentencepiece as spm
import math, time, os
from model import create_model

# ────────────────────────────────────────────────────────
# STEP 1: Dataset class — how PyTorch reads your data
# ────────────────────────────────────────────────────────

class TranslationDataset(Dataset):
    """
    Custom Dataset class.
    
    In Java, think of this as implementing an Iterator interface.
    PyTorch's DataLoader calls __len__ and __getitem__ automatically
    to feed data to the model in batches.
    """
    
    def __init__(self, data_file, sp_model, max_len=100):
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(sp_model)
        self.max_len = max_len
        self.pairs = []
        
        print(f"Loading dataset: {data_file}")
        with open(data_file, 'r', encoding='utf-8') as f:
            for line in f:
                if '|||' in line:
                    src, tgt = line.strip().split('|||', 1)
                    self.pairs.append((src, tgt))
        
        print(f"Loaded {len(self.pairs)} pairs")
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        src, tgt = self.pairs[idx]
        
        # Tokenize: text → list of integer IDs
        # encode_as_ids adds BOS (2) and EOS (3) automatically
        src_ids = self.sp.encode(src, out_type=int)[:self.max_len]
        tgt_ids = self.sp.encode(tgt, out_type=int)[:self.max_len]
        
        return torch.tensor(src_ids), torch.tensor(tgt_ids)


def collate_fn(batch):
    """
    Pad sequences to the same length within a batch.
    
    Why? Sentences have different lengths.
    "Hi" = 2 tokens, "Good morning everyone" = 4 tokens.
    Neural networks need fixed-size inputs, so we pad shorter
    sequences with zeros to match the longest in the batch.
    """
    src_batch, tgt_batch = zip(*batch)
    src_padded = nn.utils.rnn.pad_sequence(src_batch, batch_first=True, padding_value=0)
    tgt_padded = nn.utils.rnn.pad_sequence(tgt_batch, batch_first=True, padding_value=0)
    return src_padded, tgt_padded


# ────────────────────────────────────────────────────────
# STEP 2: Training loop
# ────────────────────────────────────────────────────────

def train_epoch(model, dataloader, optimizer, criterion, device, clip=1.0):
    """
    One complete pass through the training data.
    
    optimizer: Algorithm that updates weights (we use Adam)
    criterion: Loss function (measures how wrong the model is)
    clip:      Gradient clipping (prevents exploding gradients)
    """
    model.train()   # Put model in training mode (enables dropout)
    total_loss = 0
    
    for batch_idx, (src, tgt) in enumerate(dataloader):
        src = src.to(device)
        tgt = tgt.to(device)
        
        # ── Forward pass ──
        optimizer.zero_grad()          # Reset gradients from last step
        output = model(src, tgt)       # Get predictions
        
        # output: [batch, tgt_len, vocab_size]
        # tgt:    [batch, tgt_len]
        
        # Reshape for loss calculation
        # CrossEntropyLoss expects: [N, vocab_size] and [N]
        output_flat = output[:, 1:, :].reshape(-1, output.shape[-1])
        tgt_flat    = tgt[:, 1:].reshape(-1)
        
        # Calculate loss (ignore padding tokens)
        loss = criterion(output_flat, tgt_flat)
        
        # ── Backward pass ──
        loss.backward()                # Calculate gradients
        
        # Clip gradients (prevents them from becoming too large)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        
        optimizer.step()               # Update weights
        
        total_loss += loss.item()
        
        if batch_idx % 100 == 0:
            print(f"  Batch {batch_idx}/{len(dataloader)}, Loss: {loss.item():.4f}")
    
    return total_loss / len(dataloader)


def evaluate(model, dataloader, criterion, device):
    """Evaluate on validation set — no weight updates."""
    model.eval()   # Disable dropout
    total_loss = 0
    
    with torch.no_grad():   # Don't track gradients (saves memory)
        for src, tgt in dataloader:
            src = src.to(device)
            tgt = tgt.to(device)
            output = model(src, tgt, teacher_forcing_ratio=0)  # No teacher forcing at eval
            output_flat = output[:, 1:, :].reshape(-1, output.shape[-1])
            tgt_flat    = tgt[:, 1:].reshape(-1)
            loss = criterion(output_flat, tgt_flat)
            total_loss += loss.item()
    
    return total_loss / len(dataloader)


# ────────────────────────────────────────────────────────
# STEP 3: Main training script
# ────────────────────────────────────────────────────────

if __name__ == "__main__":
    
    # Configuration
    SP_MODEL   = "vaakAI_vocab.model"
    BATCH_SIZE = 32
    NUM_EPOCHS = 20
    LR         = 0.001
    
    # Device: use GPU if available (much faster!), else CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on: {device}")
    
    # Load vocabulary
    sp = spm.SentencePieceProcessor()
    sp.load(SP_MODEL)
    VOCAB_SIZE = sp.get_piece_size()
    print(f"Vocabulary size: {VOCAB_SIZE}")
    
    # Create datasets and dataloaders
    train_dataset = TranslationDataset("data/splits/train.txt", SP_MODEL)
    val_dataset   = TranslationDataset("data/splits/val.txt",   SP_MODEL)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  collate_fn=collate_fn)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    # Create model
    model = create_model(VOCAB_SIZE, device)
    
    # Optimizer: Adam — best general-purpose optimizer
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    # Learning rate scheduler: reduce LR when validation loss stops improving
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    
    # Loss function: CrossEntropy — standard for classification
    # ignore_index=0 means don't calculate loss on padding tokens
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    
    # ── Training Loop ──
    best_val_loss = float('inf')
    os.makedirs("checkpoints", exist_ok=True)
    
    print("\n" + "="*60)
    print("Starting Training!")
    print("="*60)
    
    for epoch in range(1, NUM_EPOCHS + 1):
        start_time = time.time()
        
        print(f"\nEpoch {epoch}/{NUM_EPOCHS}")
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss   = evaluate(model, val_loader, criterion, device)
        
        scheduler.step(val_loss)
        
        elapsed = time.time() - start_time
        
        # Perplexity — standard MT evaluation metric
        # Lower = better. Human-level ≈ 1-2. Decent model: 10-50.
        train_ppl = math.exp(train_loss)
        val_ppl   = math.exp(val_loss)
        
        print(f"  Train Loss: {train_loss:.4f} | Perplexity: {train_ppl:.2f}")
        print(f"  Val Loss:   {val_loss:.4f} | Perplexity: {val_ppl:.2f}")
        print(f"  Time: {elapsed:.1f}s")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'val_loss': val_loss,
                'vocab_size': VOCAB_SIZE
            }, "checkpoints/best_model.pt")
            print("  ✓ Best model saved!")
    
    print("\nTraining complete!")
    print(f"Best validation perplexity: {math.exp(best_val_loss):.2f}")
    