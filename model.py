# ══════════════════════════════════════════════════════════
# model.py — The Neural Machine Translation Model
# Sequence-to-Sequence with Attention
# Built from scratch using PyTorch
# ══════════════════════════════════════════════════════════

import torch
import torch.nn as nn
import math

# ────────────────────────────────────────────────────────
# PART 1: ENCODER
# "Read the input sentence and understand it"
# ────────────────────────────────────────────────────────

class Encoder(nn.Module):
    """
    The Encoder reads the source sentence word by word
    and produces a rich representation of its meaning.
    
    nn.Module is PyTorch's base class for all models.
    Like 'extends' in Java: class Encoder extends nn.Module
    """
    
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers, dropout):
        """
        vocab_size:  How many unique tokens exist (our vocabulary size = 16000)
        embed_size:  Size of word embedding vector (256 means each word = 256 numbers)
        hidden_size: Size of LSTM's internal memory (512 is a good start)
        num_layers:  How many stacked LSTM layers (depth of network)
        dropout:     Randomly zero out some neurons during training (prevents memorization)
        """
        super(Encoder, self).__init__()
        
        # EMBEDDING LAYER
        # Converts token IDs (integers) → dense vectors (floats)
        # Like a lookup table: token 5432 → [0.23, -0.11, 0.87, ...]
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        
        # LSTM (Long Short-Term Memory)
        # Processes the sequence step by step.
        # At each step it updates its "memory" based on current word + previous memory.
        # bidirectional=True means it reads the sentence BOTH left-to-right AND right-to-left
        # This gives context from both directions — much better understanding!
        self.lstm = nn.LSTM(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=True,       # Read forwards AND backwards
            batch_first=True          # Input shape: [batch, sequence, features]
        )
        
        # Since bidirectional doubles the output size, we project back down
        # hidden_size*2 → hidden_size
        self.fc_hidden = nn.Linear(hidden_size * 2, hidden_size)
        self.fc_cell   = nn.Linear(hidden_size * 2, hidden_size)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, src):
        """
        src shape: [batch_size, src_len]
        
        'forward' is called automatically when you do: encoder(input)
        Like the 'execute' or 'run' method of the encoder.
        """
        
        # Convert token IDs to embeddings
        # Shape: [batch_size, src_len] → [batch_size, src_len, embed_size]
        embedded = self.dropout(self.embedding(src))
        
        # Pass through LSTM
        # outputs: hidden state at every position
        # hidden:  final hidden state (the "summary")
        # cell:    LSTM cell state
        outputs, (hidden, cell) = self.lstm(embedded)
        
        # outputs shape: [batch_size, src_len, hidden_size * 2]  (bidirectional)
        # hidden shape:  [num_layers * 2, batch_size, hidden_size]
        
        # Combine forward and backward hidden states
        # hidden[-2]: last forward layer, hidden[-1]: last backward layer
        hidden = torch.tanh(
            self.fc_hidden(torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1))
        )
        cell = torch.tanh(
            self.fc_cell(torch.cat((cell[-2,:,:], cell[-1,:,:]), dim=1))
        )
        
        # outputs: all encoder hidden states (used by attention)
        # hidden, cell: initial state for decoder
        return outputs, hidden, cell


# ────────────────────────────────────────────────────────
# PART 2: ATTENTION
# "Which encoder words should I focus on right now?"
# ────────────────────────────────────────────────────────

class Attention(nn.Module):
    """
    Attention mechanism — the most important innovation in NMT.
    
    At each decoder step, instead of relying on a single context vector,
    the decoder can look at ALL encoder outputs and decide which 
    source words are most relevant for generating the current target word.
    """
    
    def __init__(self, hidden_size):
        super(Attention, self).__init__()
        
        # These layers learn WHAT to attend to
        self.attn    = nn.Linear(hidden_size * 3, hidden_size)
        self.v       = nn.Linear(hidden_size, 1, bias=False)
    
    def forward(self, hidden, encoder_outputs):
        """
        hidden:          [batch_size, hidden_size]         — current decoder state
        encoder_outputs: [batch_size, src_len, hidden*2]   — all encoder states
        """
        
        batch_size = encoder_outputs.shape[0]
        src_len    = encoder_outputs.shape[1]
        
        # Repeat decoder hidden state for each encoder position
        # [batch_size, hidden_size] → [batch_size, src_len, hidden_size]
        hidden = hidden.unsqueeze(1).repeat(1, src_len, 1)
        
        # Concatenate decoder state with each encoder output
        # Then pass through linear layer + tanh to get attention "energy"
        energy = torch.tanh(
            self.attn(torch.cat((hidden, encoder_outputs), dim=2))
        )
        
        # Project to single score per position
        # [batch_size, src_len, hidden_size] → [batch_size, src_len, 1]
        attention_scores = self.v(energy).squeeze(2)
        
        # Softmax converts scores to probabilities that sum to 1
        # [batch_size, src_len] — this is the attention distribution
        # High value = "pay a lot of attention to this source word"
        attention_weights = torch.softmax(attention_scores, dim=1)
        
        return attention_weights


# ────────────────────────────────────────────────────────
# PART 3: DECODER
# "Generate the translation one word at a time"
# ────────────────────────────────────────────────────────

class Decoder(nn.Module):
    """
    The Decoder generates the target sentence word by word.
    At each step it:
    1. Looks at what it generated so far
    2. Uses Attention to focus on relevant source words
    3. Predicts the next word
    """
    
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers, dropout):
        super(Decoder, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        self.attention  = Attention(hidden_size)
        
        # LSTM input = embedding + weighted encoder context
        # embed_size + hidden_size*2 because encoder is bidirectional
        self.lstm = nn.LSTM(
            input_size=embed_size + hidden_size * 2,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )
        
        # Final layer: predict which word comes next
        # hidden + context + embedding → vocab distribution
        self.fc_out = nn.Linear(hidden_size + hidden_size * 2 + embed_size, vocab_size)
        
        self.dropout = nn.Dropout(dropout)
        self.vocab_size = vocab_size
    
    def forward(self, tgt_token, hidden, cell, encoder_outputs):
        """
        tgt_token:       [batch_size] — the current input token
        hidden, cell:    current LSTM state
        encoder_outputs: all encoder states (for attention)
        """
        
        # Add sequence dimension
        tgt_token = tgt_token.unsqueeze(1)   # [batch, 1]
        
        # Embed the current token
        embedded = self.dropout(self.embedding(tgt_token))   # [batch, 1, embed]
        
        # Calculate attention weights
        attn_weights = self.attention(hidden, encoder_outputs)   # [batch, src_len]
        attn_weights = attn_weights.unsqueeze(1)                 # [batch, 1, src_len]
        
        # Weighted sum of encoder outputs = context vector
        context = torch.bmm(attn_weights, encoder_outputs)      # [batch, 1, hidden*2]
        
        # Combine embedding + context as LSTM input
        lstm_input = torch.cat((embedded, context), dim=2)
        
        # Pass through LSTM
        output, (hidden, cell) = self.lstm(lstm_input, (hidden.unsqueeze(0), cell.unsqueeze(0)))
        
        hidden = hidden.squeeze(0)
        cell   = cell.squeeze(0)
        output = output.squeeze(1)
        context = context.squeeze(1)
        embedded = embedded.squeeze(1)
        
        # Predict next word from combined features
        prediction = self.fc_out(torch.cat((output, context, embedded), dim=1))
        
        # prediction: [batch_size, vocab_size]
        # Each value = score for that vocabulary token being the next word
        return prediction, hidden, cell


# ────────────────────────────────────────────────────────
# PART 4: FULL SEQ2SEQ MODEL
# "Put Encoder + Decoder together"
# ────────────────────────────────────────────────────────

class Seq2Seq(nn.Module):
    """
    The complete Sequence-to-Sequence translation model.
    Combines Encoder + Decoder + manages the training loop logic.
    """
    
    def __init__(self, encoder, decoder, device):
        super(Seq2Seq, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device  = device
    
    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        """
        src: [batch_size, src_len] — source token IDs
        tgt: [batch_size, tgt_len] — target token IDs
        
        teacher_forcing_ratio:
            During training, sometimes we feed the CORRECT previous word
            to the decoder instead of its own prediction.
            This is called "teacher forcing" — it speeds up training.
            0.5 = 50% of the time use correct token, 50% use predicted token.
        """
        
        batch_size = src.shape[0]
        tgt_len    = tgt.shape[1]
        
        # Tensor to store decoder outputs (predictions at each step)
        outputs = torch.zeros(batch_size, tgt_len, self.decoder.vocab_size).to(self.device)
        
        # Encode the source sentence
        encoder_outputs, hidden, cell = self.encoder(src)
        
        # First decoder input = <bos> token (beginning of sentence)
        dec_input = tgt[:, 0]   # shape: [batch_size]
        
        # Generate target tokens one by one
        for t in range(1, tgt_len):
            
            # Decode one step
            prediction, hidden, cell = self.decoder(dec_input, hidden, cell, encoder_outputs)
            
            # Save prediction
            outputs[:, t, :] = prediction
            
            # Teacher forcing: use correct token OR model's prediction
            use_teacher = torch.rand(1).item() < teacher_forcing_ratio
            
            if use_teacher:
                dec_input = tgt[:, t]                     # Use correct token
            else:
                dec_input = prediction.argmax(dim=1)       # Use predicted token
        
        return outputs


# ────────────────────────────────────────────────────────
# PART 5: MODEL FACTORY — Create the complete model
# ────────────────────────────────────────────────────────

def create_model(vocab_size, device):
    """
    Create and initialize the full translation model.
    """
    EMBED_SIZE  = 256    # Each word → 256-dimensional vector
    HIDDEN_SIZE = 512    # LSTM internal memory size
    NUM_LAYERS  = 2      # Stack 2 LSTM layers
    DROPOUT     = 0.3    # 30% dropout for regularization
    
    encoder = Encoder(vocab_size, EMBED_SIZE, HIDDEN_SIZE, NUM_LAYERS, DROPOUT)
    decoder = Decoder(vocab_size, EMBED_SIZE, HIDDEN_SIZE, NUM_LAYERS, DROPOUT)
    model   = Seq2Seq(encoder, decoder, device).to(device)
    
    # Initialize weights (important for training stability)
    def init_weights(m):
        for name, param in m.named_parameters():
            nn.init.uniform_(param.data, -0.08, 0.08)
    
    model.apply(init_weights)
    
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model created! Trainable parameters: {total_params:,}")
    
    return model