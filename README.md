# Transformer From Scratch

A complete implementation of the Transformer architecture from *"Attention Is All You Need"* (Vaswani et al., 2017), built in PyTorch using only low-level tensor operations. It uses no `nn.Module`, no `nn.MultiheadAttention`, no `nn.Transformer`, and no `torch.optim`. Every component, from tokenization to the Adam optimizer, is written by hand as a small, individually testable function.

## Highlights

- **80 modular functions** composed bottom-up into a full encoder-decoder model, covering the data pipeline, model, training loop, and decoding utilities.
- **Training stack implemented manually:** Adam optimizer (with bias correction), Noam learning-rate warmup schedule, and label-smoothed loss. Backpropagation uses PyTorch autograd.
- **End-to-end demo** that builds a vocabulary, runs a forward pass, trains on a toy parallel corpus, and decodes next tokens.

## What's Implemented

| Area | Components |
|---|---|
| **Data pipeline** | Vocabulary building, encode/decode, padding/truncation, batching |
| **Embeddings** | Token embeddings scaled by √d_model, sinusoidal positional encoding, weight tying between embeddings and output projection |
| **Attention** | Scaled dot-product attention, multi-head attention (split / merge heads), padding masks, causal masks, mask combination |
| **Layers** | Position-wise feed-forward network, layer normalization, residual add & norm, dropout with keep-mask |
| **Encoder / Decoder** | Encoder layer and stack; decoder layer (masked self-attention, cross-attention, FFN) and stack |
| **Output** | Vocabulary projection, log-softmax |
| **Initialization** | Xavier-style weight init, parameter collection with de-duplication for tied weights |
| **Training** | Teacher forcing (right-shifted targets), label-smoothed loss, per-token averaging that ignores padding, token accuracy |
| **Optimization** | Adam (first/second moment, bias correction, in-place updates), Noam LR schedule, gradient zeroing |
| **Decoding** | Greedy argmax, GNMT length penalty, beam-search building blocks (candidate scoring, top-k selection, sequence extension, finished-beam tracking, best-beam selection) |

## Architecture

```
src ids ─► embed × √d ─► + positional enc ─► [Encoder layer × N] ─┐
                                                                  │ (cross-attention K, V)
tgt ids ─► shift right ─► embed × √d ─► + PE ─► [Decoder layer × N] ─► linear ─► log-softmax
                                                │
                           masked self-attn → cross-attn → FFN
                           (each wrapped in residual + LayerNorm)
```

## Project Structure

```
.
├── model.py       # All 80 functions, written in dependency order
├── scaffold.py    # End-to-end demo (vocab → forward → training → next-token pick)
└── README.md
```

## Getting Started

**Requirements:** Python 3.9+, PyTorch, NumPy

```bash
pip install torch numpy
python scaffold.py
```

The demo prints the vocabulary size, tensor shapes, the training loss trajectory over several steps, and the greedy next-token predictions.

## Example Usage

```python
from model import *

# Build a vocabulary and encode text
tok2id = build_token_to_id_vocab(["hello world", "good morning"])
ids = encode_sentence_to_ids("hello world", tok2id)

# Initialize a small model
enc = [init_encoder_layer_parameters(d_model=16, num_heads=2, d_ff=32) for _ in range(2)]
dec = [init_decoder_layer_parameters(d_model=16, num_heads=2, d_ff=32) for _ in range(2)]
emb = init_embedding_and_projection_parameters(vocab_size=len(tok2id), d_model=16)

# Forward pass returns log-probabilities of shape (batch, tgt_len, vocab)
log_probs = run_transformer_forward(src_batch, tgt_batch, model_params, num_heads=2, pad_id=0)
```

## Key Design Decisions

- **Functional style:** model weights are plain tensors in dictionaries rather than module attributes, which makes every operation explicit and easy to unit-test.
- **Masking:** padding and causal masks are boolean tensors combined with a bitwise AND, then applied with `-inf` before softmax.
- **Weight tying:** the target embedding and output projection share one tensor, and parameter collection de-duplicates it so the optimizer updates it once.
- **Label smoothing:** the smoothed target distribution zeros out the pad column and pad rows, and the loss is averaged over non-pad tokens only.

## What I Learned

- How attention, residual connections, and normalization fit together in the encoder-decoder architecture
- Tensor shape reasoning across batch, head, and sequence dimensions
- How masking controls information flow in training (causal) and batching (padding)
- What optimizers and learning-rate schedules actually do, by implementing Adam and Noam warmup directly

## Possible Extensions

- Wire dropout into every sublayer, as in the paper
- Add a full beam-search decoding loop that uses the existing building blocks
- Train on a real translation dataset (e.g., Multi30k) with subword tokenization
- Add unit tests comparing each function against PyTorch reference implementations

## Reference

Vaswani, A., et al. *Attention Is All You Need.* NeurIPS 2017. https://arxiv.org/abs/1706.03762
