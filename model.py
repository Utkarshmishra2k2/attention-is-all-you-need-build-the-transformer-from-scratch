"""
Attention Is All You Need: Build the Transformer From Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - build_token_to_id_vocab
def build_token_to_id_vocab(sentences, specials=('<pad>', '<bos>', '<eos>', '<unk>')):
    # TODO: build a token-to-id dict with specials first, then corpus tokens in first-seen order.
    token_to_id = {}
    for token in specials:
        if token not in token_to_id:
            token_to_id[token] = len(token_to_id)

    for sentence in sentences:
        tokens = sentence.split() if isinstance(sentence,str) else sentence
        
        
        
        for token in tokens:
            if token not in token_to_id:
                token_to_id[token] = len(token_to_id)

    return token_to_id

# Step 2 - build_id_to_token_vocab
def build_id_to_token_vocab(token_to_id):
    # TODO: build the inverse id-to-token dictionary from token_to_id

    id_to_token = {}

    for token in token_to_id:
        id_to_token[token_to_id[token]] = token

    return id_to_token

# Step 3 - encode_sentence_to_ids
def encode_sentence_to_ids(sentence, token_to_id, unk_token='<unk>'):
    # TODO: convert whitespace tokens of `sentence` to ids via `token_to_id`, using `unk_token`'s id for OOV
    unk_id = token_to_id[unk_token]
    ids = []

    for token in sentence.split():
        ids.append(token_to_id.get(token,unk_id))
    
    return ids

# Undertanding Example
# token_to_id = {
#     "hello": 1,
#     "world": 2,
#     "<UNK>": 0,
# }

# encode_sentence_to_ids("hello there world", token_to_id, "<UNK>")
# # [1, 0, 2]

# Step 4 - decode_ids_to_tokens
def decode_ids_to_tokens(ids, id_to_token):
    # TODO: map each id in ids to its token string via id_to_token and return the list
    tokens = []

    for token_id in ids:
        token = id_to_token[token_id]
        tokens.append(token)

    return tokens

# Step 5 - pad_id_sequence
def pad_id_sequence(ids, max_len, pad_id):
    # TODO: return a list of length exactly max_len, padding with pad_id or truncating.
    ids = list(ids)[:max_len]
    return ids + [pad_id] * (max_len - len(ids))

# Step 6 - stack_padded_sequences_to_batch
import torch

def stack_padded_sequences_to_batch(padded_sequences):
    """Stack a list of equal-length padded id sequences into a 2D LongTensor batch."""
    # TODO: stack padded id sequences into a (B, L) torch.long tensor
    return torch.tensor(padded_sequences, dtype=torch.long)

# Step 7 - scale_embeddings_by_sqrt_d_model
import math
import torch

def scale_embeddings_by_sqrt_d_model(embeddings, d_model):
    """Scale a token embedding tensor by sqrt(d_model)."""
    # TODO: rescale embeddings by sqrt(d_model) as in the original Transformer paper
    scalar = embeddings.new_tensor(d_model).sqrt()
    return embeddings * scalar

# Step 8 - compute_positional_div_term
import torch

def compute_positional_div_term(d_model):
    # TODO: return a 1D FloatTensor of length d_model // 2 holding the sinusoidal frequency divisors
    return torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32)
        * (-math.log(10000.0) / d_model))

# Step 9 - build_position_index_column
import torch

def build_position_index_column(max_len):
    """Return a (max_len, 1) float tensor of [0, 1, ..., max_len-1]."""
    # TODO: build a column vector of position indices from 0 to max_len-1
    return torch.arange(max_len,dtype = torch.float).unsqueeze(1)
# arange means “a range” and unsqueeze() adds a new dimension of size 1.

# Step 10 - fill_even_indices_with_sin
import torch

def fill_even_indices_with_sin(pe, position, div_term):
    """Fill even feature indices of pe with sin(position * div_term)."""
    # TODO: write sin(position * div_term) into the even-indexed columns of pe and return it
    pe[:,0::2] = torch.sin(position*div_term)
    return pe

# Step 11 - fill_odd_indices_with_cos
import torch

def fill_odd_indices_with_cos(pe, position, div_term):
    # TODO: fill the odd-indexed columns of pe with cos(position * div_term)
    pe[:,1::2] = torch.cos(position*div_term)
    return pe

# Step 12 - build_sinusoidal_positional_encoding
import torch

def build_sinusoidal_positional_encoding(max_len, d_model):
    """Assemble the (max_len, d_model) sinusoidal positional encoding matrix."""
    # TODO: build the (max_len, d_model) sinusoidal positional encoding matrix

    pe = torch.zeros(max_len, d_model, dtype=torch.float32)

    div_term = compute_positional_div_term(d_model)
    position = build_position_index_column(max_len)

    pe = fill_even_indices_with_sin(pe, position, div_term)
    pe = fill_odd_indices_with_cos(pe, position, div_term)

    return pe

# Step 13 - add_positional_encoding_to_embeddings
import torch

def add_positional_encoding_to_embeddings(embedded_batch, positional_encoding):
    # TODO: add the first L rows of positional_encoding to embedded_batch and return the sum.
    L = embedded_batch.shape[1]
    return embedded_batch + positional_encoding[:L, :]

# Step 14 - build_padding_mask
import torch

def build_padding_mask(token_ids, pad_id):
    """Return a (B, 1, 1, L) bool mask: True where token_ids != pad_id."""
    # TODO: build a boolean mask marking non-pad positions, shaped for broadcasting against attention scores
    return (token_ids != pad_id).unsqueeze(1).unsqueeze(2)

# Step 15 - build_causal_mask
import torch

def build_causal_mask(seq_len):
    """Return a (1, 1, seq_len, seq_len) bool mask, True on and below diagonal."""
    # TODO: build a lower-triangular boolean causal mask of shape (1, 1, seq_len, seq_len)
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)

# Step 16 - combine_padding_and_causal_masks
import torch

def combine_padding_and_causal_masks(padding_mask, causal_mask):
    # TODO: combine a (B,1,1,L) padding mask with a (1,1,L,L) causal mask into (B,1,L,L).
    return padding_mask & causal_mask

# Step 17 - compute_raw_attention_scores
import torch

def compute_raw_attention_scores(query, key):
    """Compute raw attention scores Q @ K^T over the last two dimensions."""
    # TODO: matmul query with the transpose of key over the last two axes
    return torch.matmul(query, key.transpose(-2, -1))

# Step 18 - scale_attention_scores
import torch
import math

def scale_attention_scores(scores, d_k):
    # TODO: divide raw attention scores by sqrt(d_k) to stabilize softmax inputs
    return scores / math.sqrt(d_k)

# Step 19 - mask_attention_scores_with_neg_inf
import torch

def mask_attention_scores_with_neg_inf(scores, mask):
    """Set entries of scores where mask is False to -inf."""
    # TODO: replace blocked positions of scores with negative infinity
    return scores.masked_fill(~mask, float('-inf'))

# Step 20 - softmax_attention_weights
import torch

def softmax_attention_weights(masked_scores):
    # TODO: softmax over the last axis, zeroing rows that are entirely -inf
    weights = torch.softmax(masked_scores, dim=-1)
    return torch.nan_to_num(weights, nan=0.0)

# Step 21 - apply_attention_weights_to_values
import torch

def apply_attention_weights_to_values(attention_weights, value):
    """Multiply attention weights by the value matrix to produce context vectors."""
    # TODO: combine attention weights (..., Lq, Lk) with value (..., Lk, d_v)
    return torch.matmul(attention_weights, value)

# Step 22 - scaled_dot_product_attention
import torch

def scaled_dot_product_attention(query, key, value, mask=None):
    """Run scaled dot-product attention; return (context, attention_weights)."""
    # TODO: chain raw scores, scale by sqrt(d_k), optionally mask, softmax, then mix values
    # Step 1: Compute raw attention scores
    scores = compute_raw_attention_scores(query, key)

    # Step 2: Scale by sqrt(d_k)
    d_k = query.shape[-1]
    scores = scale_attention_scores(scores, d_k)

    # Step 3: Apply mask if provided
    if mask is not None:
        scores = mask_attention_scores_with_neg_inf(scores, mask)

    # Step 4: Apply softmax
    attention_weights = softmax_attention_weights(scores)

    # Step 5: Compute context vectors
    context = apply_attention_weights_to_values(attention_weights, value)

    return context, attention_weights

# Step 23 - split_last_dim_into_heads
import torch

def split_last_dim_into_heads(tensor, num_heads):
    # TODO: reshape (B, L, d_model) into (B, L, num_heads, d_model // num_heads)
    B, L, d_model = tensor.shape
    d_k = d_model // num_heads
    return tensor.reshape(B, L, num_heads, d_k)

# Step 24 - transpose_heads_before_sequence
import torch

def transpose_heads_before_sequence(split_tensor):
    # TODO: rearrange (B, L, num_heads, d_k) into (B, num_heads, L, d_k).
    return split_tensor.transpose(1, 2).float()

# Step 25 - merge_heads_back_to_model_dim
import torch

def merge_heads_back_to_model_dim(multi_head_tensor):
    # TODO: merge the head axis back into the feature axis to reconstruct d_model
    B, num_heads, L, d_k = multi_head_tensor.shape
    return multi_head_tensor.transpose(1, 2).contiguous().view(B, L, num_heads * d_k)

# Step 26 - apply_linear_projection
def apply_linear_projection(x, weight, bias):
    # TODO: return x @ weight^T + bias (bias may be None) with shape (..., out_features)
    return x @ weight.T + bias if bias is not None else x @ weight.T

# Step 27 - project_to_query_key_value
def project_to_query_key_value(x, w_q, b_q, w_k, b_k, w_v, b_v):
    # TODO: project x into separate query, key, and value tensors via three linear layers
    q = apply_linear_projection(x, w_q, b_q)
    k = apply_linear_projection(x, w_k, b_k)
    v = apply_linear_projection(x, w_v, b_v)

    return q, k, v

# Step 28 - split_qkv_into_heads
import torch

def split_qkv_into_heads(q, k, v, num_heads):
    # TODO: split each of q, k, v into (B, num_heads, L, d_k) and return as a tuple
    q_h = transpose_heads_before_sequence(split_last_dim_into_heads(q, num_heads))
    k_h = transpose_heads_before_sequence(split_last_dim_into_heads(k, num_heads))
    v_h = transpose_heads_before_sequence(split_last_dim_into_heads(v, num_heads))

    return q_h, k_h, v_h

# Step 29 - multi_head_scaled_dot_product_attention
import torch

def multi_head_scaled_dot_product_attention(q_h, k_h, v_h, mask=None):
    # TODO: run scaled dot-product attention over per-head Q, K, V and return (context, weights)
    context, weights = scaled_dot_product_attention(
        q_h, k_h, v_h, mask=mask
    )

    return context, weights

# Step 30 - merge_heads_and_project_output
import torch

def merge_heads_and_project_output(context, w_o, b_o):
    # TODO: merge the head axis back into d_model and apply the output linear projection.
    # Step 1: Merge attention heads
    merged = merge_heads_back_to_model_dim(context)

    # Step 2: Apply output linear projection
    output = apply_linear_projection(merged, w_o, b_o)

    return output

# Step 31 - assemble_multi_head_attention_forward
def assemble_multi_head_attention_forward(query, key, value, w_q, w_k, w_v, w_o, num_heads, mask=None):
    # TODO: project Q/K/V, split into heads, run scaled dot-product attention, merge heads, output projection.
    q = apply_linear_projection(query, w_q, None)
    k = apply_linear_projection(key, w_k, None)
    v = apply_linear_projection(value, w_v, None)

    # Step 2: Split into multiple heads
    q_h, k_h, v_h = split_qkv_into_heads(q, k, v, num_heads)

    # Step 3: Compute attention
    context, attention_weights = scaled_dot_product_attention(
        q_h, k_h, v_h, mask=mask
    )

    # Step 4: Merge heads and project output
    output = merge_heads_and_project_output(context, w_o, None)

    # Step 5: Return only output tensor
    return output

# Step 32 - apply_ffn_first_linear_and_relu
import torch
import torch.nn.functional as F

def apply_ffn_first_linear_and_relu(x, w1, b1):
    # TODO: project x by w1, add b1, then apply a ReLU activation.
    return F.relu(torch.matmul(x, w1) + b1)

# Step 33 - apply_ffn_second_linear
import torch

def apply_ffn_second_linear(hidden, w2, b2):
    # TODO: project hidden (..., d_ff) back to (..., d_model) via w2 and b2.
    return torch.matmul(hidden, w2) + b2

# Step 34 - position_wise_feed_forward_network
def position_wise_feed_forward_network(x, w1, b1, w2, b2):
    # TODO: compose the two FFN linears with a ReLU in between, returning shape (B, T, d_model).
    hidden = apply_ffn_first_linear_and_relu(x, w1, b1)
    output = apply_ffn_second_linear(hidden, w2, b2)
    return output

# Step 35 - compute_layer_norm_mean_and_variance
import torch

def compute_layer_norm_mean_and_variance(x):
    # TODO: return (mean, variance) reduced over the last dim with shape (..., 1)
    mean = torch.mean(x, dim=-1, keepdim=True)
    variance = torch.var(x, dim=-1, keepdim=True, unbiased=False)
    return mean, variance

# Step 36 - normalize_and_scale_with_gamma_beta
import torch

def normalize_and_scale_with_gamma_beta(x, gamma, beta, eps=1e-5):
    # TODO: standardize x along the last axis then apply gamma and beta affine transform
    mean, variance = compute_layer_norm_mean_and_variance(x)
    x_normalized = (x - mean) / torch.sqrt(variance + eps)
    return gamma * x_normalized + beta

# Step 37 - apply_residual_add_and_norm
import torch

def apply_residual_add_and_norm(residual_input, sublayer_output, gamma, beta, eps=1e-5):
    # TODO: combine the residual with the sublayer output and layer-normalize the result.
    combined = residual_input + sublayer_output
    return normalize_and_scale_with_gamma_beta(combined, gamma, beta, eps)

# Step 38 - apply_dropout_with_keep_mask
def apply_dropout_with_keep_mask(x, keep_mask, keep_prob):
    # TODO: multiply x by the boolean keep_mask and rescale by 1/keep_prob.
    return x * keep_mask.to(x.dtype) / keep_prob

# Step 39 - encoder_layer_self_attention_sublayer
def encoder_layer_self_attention_sublayer(x, w_q, w_k, w_v, w_o, gamma, beta, num_heads, src_mask):
    # TODO: run multi-head self-attention on x and wrap with residual add-and-norm.
    attention_output = assemble_multi_head_attention_forward(
        x, x, x, w_q, w_k, w_v, w_o, num_heads, mask=src_mask
    )
    
    output = apply_residual_add_and_norm(
        x, attention_output, gamma, beta
    )
    
    return output

# Step 40 - encoder_layer_feed_forward_sublayer
def encoder_layer_feed_forward_sublayer(x, w1, b1, w2, b2, gamma, beta):
    # TODO: run the position-wise FFN on x and wrap it with residual add-and-norm.
    ffn_output = position_wise_feed_forward_network(x, w1, b1, w2, b2)
    
    output = apply_residual_add_and_norm(
        x, ffn_output, gamma, beta
    )
    
    return output

# Step 41 - assemble_encoder_layer
def assemble_encoder_layer(x, layer_params, num_heads, src_mask):
    # TODO: chain the self-attention sublayer and the feed-forward sublayer using layer_params.
    attn_output = encoder_layer_self_attention_sublayer(
        x,
        layer_params["w_q"],
        layer_params["w_k"],
        layer_params["w_v"],
        layer_params["w_o"],
        layer_params["attn_gamma"],
        layer_params["attn_beta"],
        num_heads,
        src_mask
    )

    output = encoder_layer_feed_forward_sublayer(
        attn_output,
        layer_params["w1"],
        layer_params["b1"],
        layer_params["w2"],
        layer_params["b2"],
        layer_params["ffn_gamma"],
        layer_params["ffn_beta"]
    )

    return output

# Step 42 - stack_encoder_layers
def stack_encoder_layers(x, encoder_layer_params_list, num_heads, src_mask):
    # TODO: sequentially apply each encoder layer to the running hidden state and return the final tensor.
    for layer_params in encoder_layer_params_list:
        x = assemble_encoder_layer(x, layer_params, num_heads, src_mask)
    
    return x

# Step 43 - decoder_layer_masked_self_attention_sublayer
import torch

def decoder_layer_masked_self_attention_sublayer(y, w_q, w_k, w_v, w_o, gamma, beta, num_heads, tgt_mask):
    # TODO: run masked multi-head self-attention on y and wrap with residual add-and-norm.
    # Step 1: Apply masked multi-head self-attention
    attention_output = assemble_multi_head_attention_forward(
        query=y,
        key=y,
        value=y,
        w_q=w_q,
        w_k=w_k,
        w_v=w_v,
        w_o=w_o,
        num_heads=num_heads,
        mask=tgt_mask
    )

    # Step 2: Apply residual connection and layer normalization
    output = apply_residual_add_and_norm(
        residual_input=y,
        sublayer_output=attention_output,
        gamma=gamma,
        beta=beta
    )

    return output

# Step 44 - decoder_layer_cross_attention_sublayer
import torch

def decoder_layer_cross_attention_sublayer(y, encoder_output, w_q, w_k, w_v, w_o, gamma, beta, num_heads, src_mask):
    # TODO: run multi-head cross-attention (Q from y, K/V from encoder_output) and wrap with add-and-norm
    # Step 1: Expand source mask if needed
    if src_mask is not None and src_mask.dim() == 2:
        src_mask = src_mask[:, None, None, :]

    # Step 2: Apply multi-head cross-attention
    attention_output = assemble_multi_head_attention_forward(
        query=y,
        key=encoder_output,
        value=encoder_output,
        w_q=w_q,
        w_k=w_k,
        w_v=w_v,
        w_o=w_o,
        num_heads=num_heads,
        mask=src_mask
    )

    # Step 3: Apply residual connection and layer normalization
    output = apply_residual_add_and_norm(
        residual_input=y,
        sublayer_output=attention_output,
        gamma=gamma,
        beta=beta
    )

    return output

# Step 45 - decoder_layer_feed_forward_sublayer
import torch

def decoder_layer_feed_forward_sublayer(y, w1, b1, w2, b2, gamma, beta):
    # TODO: run the position-wise FFN on y and wrap it with residual add-and-norm
    # Step 1: Apply position-wise feed-forward network
    ffn_output = position_wise_feed_forward_network(
        y, w1, b1, w2, b2
    )

    # Step 2: Apply residual connection and layer normalization
    output = apply_residual_add_and_norm(
        residual_input=y,
        sublayer_output=ffn_output,
        gamma=gamma,
        beta=beta
    )

    return output

# Step 46 - assemble_decoder_layer
def assemble_decoder_layer(y, encoder_output, layer_params, num_heads, src_mask, tgt_mask):
    """Run a full decoder layer: masked self-attention, cross-attention, then FFN.

    layer_params keys (all torch tensors):
      masked self-attention : w_q_self, w_k_self, w_v_self, w_o_self, self_gamma, self_beta
      cross-attention       : w_q_cross, w_k_cross, w_v_cross, w_o_cross, cross_gamma, cross_beta
      feed-forward          : w1, b1, w2, b2, ffn_gamma, ffn_beta
    """
    # TODO: chain the three decoder sublayers using params from layer_params.
    # Step 1: Masked Multi-Head Self-Attention
    y = decoder_layer_masked_self_attention_sublayer(
        y,
        layer_params["w_q_self"],
        layer_params["w_k_self"],
        layer_params["w_v_self"],
        layer_params["w_o_self"],
        layer_params["self_gamma"],
        layer_params["self_beta"],
        num_heads,
        tgt_mask
    )

    # Step 2: Encoder-Decoder Cross-Attention
    y = decoder_layer_cross_attention_sublayer(
        y,
        encoder_output,
        layer_params["w_q_cross"],
        layer_params["w_k_cross"],
        layer_params["w_v_cross"],
        layer_params["w_o_cross"],
        layer_params["cross_gamma"],
        layer_params["cross_beta"],
        num_heads,
        src_mask
    )

    # Step 3: Position-Wise Feed-Forward Network
    y = decoder_layer_feed_forward_sublayer(
        y,
        layer_params["w1"],
        layer_params["b1"],
        layer_params["w2"],
        layer_params["b2"],
        layer_params["ffn_gamma"],
        layer_params["ffn_beta"]
    )

    return y

# Step 47 - stack_decoder_layers
def stack_decoder_layers(y, encoder_output, decoder_layer_params_list, num_heads, src_mask, tgt_mask):
    # TODO: sequentially apply each decoder layer to the running target hidden state.
    # Sequentially apply each decoder layer
    for layer_params in decoder_layer_params_list:
        y = assemble_decoder_layer(
            y,
            encoder_output,
            layer_params,
            num_heads,
            src_mask,
            tgt_mask
        )

    return y

# Step 48 - apply_final_output_projection
def apply_final_output_projection(decoder_output, output_projection_weight, output_projection_bias=None):
    # TODO: project decoder hidden states (B, T, D) to vocabulary logits (B, T, V).
    # Project decoder hidden states to vocabulary logits
    logits = apply_linear_projection(
        decoder_output,
        output_projection_weight,
        output_projection_bias
    )

    return logits

# Step 49 - tie_output_projection_to_token_embeddings
import torch

def tie_output_projection_to_token_embeddings(token_embedding_weight):
    """Return an output projection weight that shares storage with token_embedding_weight.

    Input shape: (vocab_size, d_model). Output shape: (d_model, vocab_size).
    """
    # TODO: return an output projection weight tied to the token embedding matrix
    return token_embedding_weight.T

# Step 50 - apply_log_softmax_over_vocab
import torch
import torch.nn.functional as F
def apply_log_softmax_over_vocab(logits):
    # TODO: Convert decoder logits (B, T, V) into log probabilities over the vocabulary axis.
    return F.log_softmax(logits, dim=-1)

# Step 51 - run_transformer_forward
import torch
import torch.nn.functional as F

def run_transformer_forward(src_ids, tgt_ids, model_params, num_heads, pad_id):
    # model_params keys: src_embedding, tgt_embedding, encoder_layers, decoder_layers, output_projection
    # TODO: embed src with src_embedding and tgt with tgt_embedding, add PE, build masks,
    #       run encoder/decoder, project to log probs.
    # Step 1: Get embedding weights
    src_embedding = model_params["src_embedding"]
    tgt_embedding = model_params["tgt_embedding"]

    # Step 2: Get model dimension
    d_model = src_embedding.shape[1]

    # Step 3: Embed source and target tokens
    src = F.embedding(src_ids, src_embedding)
    tgt = F.embedding(tgt_ids, tgt_embedding)

    # Step 4: Scale embeddings
    src = scale_embeddings_by_sqrt_d_model(src, d_model)
    tgt = scale_embeddings_by_sqrt_d_model(tgt, d_model)

    # Step 5: Build sinusoidal positional encodings
    src_len = src_ids.shape[1]
    tgt_len = tgt_ids.shape[1]

    src_pe = build_sinusoidal_positional_encoding(src_len, d_model)
    tgt_pe = build_sinusoidal_positional_encoding(tgt_len, d_model)

    # Match positional encoding device and dtype
    src_pe = src_pe.to(device=src.device, dtype=src.dtype)
    tgt_pe = tgt_pe.to(device=tgt.device, dtype=tgt.dtype)

    # Step 6: Add positional encodings
    src = add_positional_encoding_to_embeddings(src, src_pe)
    tgt = add_positional_encoding_to_embeddings(tgt, tgt_pe)

    # Step 7: Build source padding mask
    src_mask = build_padding_mask(src_ids, pad_id)

    # Step 8: Build target padding and causal masks
    tgt_padding_mask = build_padding_mask(tgt_ids, pad_id)
    tgt_causal_mask = build_causal_mask(tgt_len)

    tgt_mask = combine_padding_and_causal_masks(
        tgt_padding_mask,
        tgt_causal_mask
    )

    # Step 9: Run Transformer encoder
    encoder_output = stack_encoder_layers(
        src,
        model_params["encoder_layers"],
        num_heads,
        src_mask
    )

    # Step 10: Run Transformer decoder
    decoder_output = stack_decoder_layers(
        tgt,
        encoder_output,
        model_params["decoder_layers"],
        num_heads,
        src_mask,
        tgt_mask
    )

    # Step 11: Project decoder output to vocabulary logits
    logits = apply_final_output_projection(
        decoder_output,
        model_params["output_projection"]
    )

    # Step 12: Convert logits to log probabilities
    log_probs = apply_log_softmax_over_vocab(logits)

    return log_probs

# Step 52 - init_encoder_layer_parameters
import torch
import math

def init_encoder_layer_parameters(d_model, num_heads, d_ff):
    """Return a dict of leaf tensors with requires_grad=True for one encoder layer."""
    # TODO: allocate w_q, w_k, w_v, w_o, w1, b1, w2, b2, attn_gamma, attn_beta, ffn_gamma, ffn_beta.
    # Initialize weight matrices using Xavier-style scaling
    def init_weight(in_dim, out_dim):
        std = math.sqrt(2.0 / (in_dim + out_dim))
        return (torch.randn(in_dim, out_dim, dtype=torch.float32) * std).requires_grad_()

    params = {
        # Step 1: Self-attention projection matrices
        "w_q": init_weight(d_model, d_model),
        "w_k": init_weight(d_model, d_model),
        "w_v": init_weight(d_model, d_model),
        "w_o": init_weight(d_model, d_model),

        # Step 2: Feed-forward network parameters
        "w1": init_weight(d_model, d_ff),
        "b1": torch.zeros(d_ff, dtype=torch.float32, requires_grad=True),
        "w2": init_weight(d_ff, d_model),
        "b2": torch.zeros(d_model, dtype=torch.float32, requires_grad=True),

        # Step 3: Attention LayerNorm parameters
        "attn_gamma": torch.ones(d_model, dtype=torch.float32, requires_grad=True),
        "attn_beta": torch.zeros(d_model, dtype=torch.float32, requires_grad=True),

        # Step 4: Feed-forward LayerNorm parameters
        "ffn_gamma": torch.ones(d_model, dtype=torch.float32, requires_grad=True),
        "ffn_beta": torch.zeros(d_model, dtype=torch.float32, requires_grad=True)
    }

    return params

# Step 53 - init_decoder_layer_parameters
import torch

def init_decoder_layer_parameters(d_model, num_heads, d_ff):
    # TODO: return a dict of requires_grad tensors for one decoder layer

    # Initialize weights using Xavier-style initialization
    def init_weight(in_dim, out_dim):
        std = math.sqrt(2.0 / (in_dim + out_dim))
        return (torch.randn(in_dim, out_dim, dtype=torch.float32) * std).requires_grad_()

    params = {
        # Step 1: Masked Self-Attention Weights
        "w_q_self": init_weight(d_model, d_model),
        "w_k_self": init_weight(d_model, d_model),
        "w_v_self": init_weight(d_model, d_model),
        "w_o_self": init_weight(d_model, d_model),

        # Step 2: Cross-Attention Weights
        "w_q_cross": init_weight(d_model, d_model),
        "w_k_cross": init_weight(d_model, d_model),
        "w_v_cross": init_weight(d_model, d_model),
        "w_o_cross": init_weight(d_model, d_model),

        # Step 3: Feed-Forward Network Weights and Biases
        "w1": init_weight(d_model, d_ff),
        "b1": torch.zeros(d_ff, dtype=torch.float32, requires_grad=True),
        "w2": init_weight(d_ff, d_model),
        "b2": torch.zeros(d_model, dtype=torch.float32, requires_grad=True),

        # Step 4: Masked Self-Attention LayerNorm
        "self_gamma": torch.ones(d_model, dtype=torch.float32, requires_grad=True),
        "self_beta": torch.zeros(d_model, dtype=torch.float32, requires_grad=True),

        # Step 5: Cross-Attention LayerNorm
        "cross_gamma": torch.ones(d_model, dtype=torch.float32, requires_grad=True),
        "cross_beta": torch.zeros(d_model, dtype=torch.float32, requires_grad=True),

        # Step 6: Feed-Forward LayerNorm
        "ffn_gamma": torch.ones(d_model, dtype=torch.float32, requires_grad=True),
        "ffn_beta": torch.zeros(d_model, dtype=torch.float32, requires_grad=True)
    }

    return params

# Step 54 - init_embedding_and_projection_parameters
import torch

def init_embedding_and_projection_parameters(vocab_size, d_model, tie_weights=True):
    """Allocate src/tgt embeddings and output projection (optionally tied)."""
    # TODO: allocate three (vocab_size, d_model) tensors with requires_grad=True

    # Step 1: Initialize source embedding
    src_embedding = torch.randn(
        vocab_size, d_model, dtype=torch.float32, requires_grad=True
    )

    # Step 2: Initialize target embedding
    tgt_embedding = torch.randn(
        vocab_size, d_model, dtype=torch.float32, requires_grad=True
    )

    # Step 3: Initialize or tie output projection
    if tie_weights:
        output_projection = tgt_embedding
    else:
        output_projection = torch.randn(
            vocab_size, d_model, dtype=torch.float32, requires_grad=True
        )

    # Step 4: Return parameter dictionary
    return {
        "src_embedding": src_embedding,
        "tgt_embedding": tgt_embedding,
        "output_projection": output_projection
    }

# Step 55 - collect_model_parameters_into_list
import torch

def collect_model_parameters_into_list(encoder_layer_params, decoder_layer_params, embedding_params):
    # TODO: walk the encoder, decoder, and embedding dicts and return a flat deduped list of tensors

    parameters = []
    seen = set()

    # Step 1: Collect encoder layer parameters
    for layer_params in encoder_layer_params:
        for param in layer_params.values():
            if param.requires_grad and id(param) not in seen:
                parameters.append(param)
                seen.add(id(param))

    # Step 2: Collect decoder layer parameters
    for layer_params in decoder_layer_params:
        for param in layer_params.values():
            if param.requires_grad and id(param) not in seen:
                parameters.append(param)
                seen.add(id(param))

    # Step 3: Collect embedding and projection parameters
    for param in embedding_params.values():
        if param.requires_grad and id(param) not in seen:
            parameters.append(param)
            seen.add(id(param))

    return parameters

# Step 56 - shift_targets_right_with_start_token
def shift_targets_right_with_start_token(target_ids, start_token_id):
    # TODO: prepend start_token_id and drop the last column so output shape matches target_ids
    # Create output tensor with same shape, dtype, and device
    shifted = target_ids.clone()

    # Shift target tokens one position to the right
    shifted[:, 1:] = target_ids[:, :-1]

    # Insert start token at the first position
    shifted[:, 0] = start_token_id

    return shifted

# Step 57 - compute_noam_learning_rate
def compute_noam_learning_rate(step, d_model, warmup_steps):
    # TODO: return the Noam warmup learning rate for the given step.

    lr = (d_model ** -0.5) * min(
        step ** -0.5,
        step * (warmup_steps ** -1.5)
    )

    return float(lr)

# Step 58 - build_uniform_smoothing_distribution
import torch

def build_uniform_smoothing_distribution(shape, vocab_size, epsilon):
    # TODO: return a float tensor of `shape` filled with epsilon / (vocab_size - 2).
    # Calculate uniform smoothing value
    smoothing_value = epsilon / (vocab_size - 2)

    # Create tensor filled with smoothing value
    return torch.full(shape, smoothing_value, dtype=torch.float32)

# Step 59 - set_confidence_on_gold_tokens
import torch

def set_confidence_on_gold_tokens(smoothed_distribution, gold_token_ids, confidence):
    """Place confidence mass at gold-token positions of a smoothed target distribution."""
    # TODO: write the confidence value at each gold token id along the vocab axis

    # Step 1: Clone to avoid modifying the original tensor
    output = smoothed_distribution.clone()

    # Step 2: Set confidence at gold token positions
    output.scatter_(
        dim=-1,
        index=gold_token_ids.unsqueeze(-1),
        src=torch.full_like(gold_token_ids.unsqueeze(-1), confidence, dtype=output.dtype)
    )

    return output

# Step 60 - zero_pad_column_and_pad_token_rows
import torch

def zero_pad_column_and_pad_token_rows(smoothed_distribution, gold_token_ids, pad_id):
    # TODO: zero the pad column and the rows where the gold token equals pad_id
    # Step 1: Clone to avoid modifying the original tensor
    output = smoothed_distribution.clone()

    # Step 2: Zero out the padding token column
    output[:, :, pad_id] = 0.0

    # Step 3: Identify rows where gold token equals pad_id
    pad_mask = (gold_token_ids == pad_id)

    # Step 4: Zero out entire padding rows
    output[pad_mask] = 0.0

    return output

# Step 61 - compute_label_smoothed_kl_loss
import torch

def compute_label_smoothed_kl_loss(log_probabilities, smoothed_distribution):
    """Return the summed KL loss over all (batch, time, vocab) entries."""
    # TODO: combine log_probabilities with the smoothed target distribution into a scalar loss

    loss = (smoothed_distribution * -log_probabilities).sum()

    return loss

# Step 62 - average_loss_over_non_pad_tokens
import torch

def average_loss_over_non_pad_tokens(total_loss, gold_token_ids, pad_id):
    # TODO: divide total_loss by the count of non-pad tokens in gold_token_ids
    # Step 1: Count non-padding tokens
  # Count non-padding tokens
    non_pad_count = (gold_token_ids != pad_id).sum()

    # Ensure denominator is at least 1
    non_pad_count = non_pad_count.clamp(min=1)

    # Calculate average loss
    return total_loss / non_pad_count

# Step 63 - compute_token_accuracy_ignoring_pad
import torch

def compute_token_accuracy_ignoring_pad(log_probabilities, gold_token_ids, pad_id):
    # TODO: argmax over vocab, compare to gold, average over non-pad positions only
    # Step 1: Get predicted token IDs
    predicted_ids = log_probabilities.argmax(dim=-1)

    # Step 2: Identify non-padding positions
    non_pad_mask = (gold_token_ids != pad_id)

    # Step 3: Count correct predictions (ignoring padding)
    correct = ((predicted_ids == gold_token_ids) & non_pad_mask).sum()

    # Step 4: Count non-padding tokens
    total = non_pad_mask.sum()

    # Step 5: Handle all-padding case
    if total.item() == 0:
        return torch.tensor(0.0, device=log_probabilities.device)

    # Step 6: Calculate accuracy
    accuracy = correct.float() / total.float()

    return accuracy

# Step 64 - initialize_adam_optimizer_state
import torch

def initialize_adam_optimizer_state(parameter_list):
    """Allocate Adam m, v zero buffers and a step counter t=0."""
    # TODO: allocate zero buffers for first and second moments, plus step counter

    # Initialize first moment buffers
    m = [torch.zeros_like(param, requires_grad=False) for param in parameter_list]

    # Initialize second moment buffers
    v = [torch.zeros_like(param, requires_grad=False) for param in parameter_list]

    # Initialize step counter
    t = 0

    return {
        "m": m,
        "v": v,
        "t": t
    }

# Step 65 - update_adam_first_moment
import torch

def update_adam_first_moment(m_prev, grad, beta1):
    """Return m_t = beta1 * m_prev + (1 - beta1) * grad."""
    # TODO: apply the Adam first-moment EMA update and return the new tensor

    with torch.no_grad():
        m_t = beta1 * m_prev + (1 - beta1) * grad

    return m_t

# Step 66 - update_adam_second_moment
import torch

def update_adam_second_moment(v_prev, grad, beta2):
    """Return v_t = beta2 * v_prev + (1 - beta2) * grad ** 2."""
    # TODO: apply Adam's EMA update for the second moment of the gradient

    with torch.no_grad():
        v_t = beta2 * v_prev + (1 - beta2) * grad ** 2

    return v_t

# Step 67 - apply_adam_bias_correction
import torch

def apply_adam_bias_correction(m_t, v_t, beta1, beta2, step):
    """Return bias-corrected (m_hat, v_hat) for Adam at the given step."""
    # TODO: divide each moment by (1 - beta**step) using its respective beta

    with torch.no_grad():
        m_hat = m_t / (1 - beta1 ** step)
        v_hat = v_t / (1 - beta2 ** step)

    return m_hat, v_hat

# Step 68 - compute_adam_parameter_update
import torch

def compute_adam_parameter_update(m_hat, v_hat, learning_rate, epsilon):
    """Return delta = learning_rate * m_hat / (sqrt(v_hat) + epsilon); the caller subtracts it."""
    # TODO: compute the Adam step from the bias-corrected moments without tracking gradients

    with torch.no_grad():
        delta = learning_rate * m_hat / (torch.sqrt(v_hat) + epsilon)

    return delta

# Step 69 - apply_adam_step_to_all_parameters
import torch

def apply_adam_step_to_all_parameters(parameter_list, optimizer_state, learning_rate, beta1=0.9, beta2=0.98, epsilon=1e-9):
    # TODO: increment t, then for each param with a grad update m, v, bias-correct, and subtract delta in place.

    # Step 1: Increment optimizer step counter
    optimizer_state["t"] += 1
    step = optimizer_state["t"]

    # Step 2: Update parameters without tracking gradients
    with torch.no_grad():
        for i, param in enumerate(parameter_list):

            # Skip parameters without gradients
            if param.grad is None:
                continue

            grad = param.grad

            # Step 3: Update first moment
            optimizer_state["m"][i] = update_adam_first_moment(
                optimizer_state["m"][i], grad, beta1
            )

            # Step 4: Update second moment
            optimizer_state["v"][i] = update_adam_second_moment(
                optimizer_state["v"][i], grad, beta2
            )

            # Step 5: Apply bias correction
            m_hat, v_hat = apply_adam_bias_correction(
                optimizer_state["m"][i],
                optimizer_state["v"][i],
                beta1,
                beta2,
                step
            )

            # Step 6: Compute Adam parameter update
            delta = compute_adam_parameter_update(
                m_hat,
                v_hat,
                learning_rate,
                epsilon
            )

            # Step 7: Update parameter in place
            param.sub_(delta)

    return optimizer_state

# Step 70 - zero_all_parameter_gradients
import torch

def zero_all_parameter_gradients(parameter_list):
    """Clear the .grad of every parameter tensor before the next backward pass."""
    # TODO: clear the accumulated gradient on every parameter tensor in the list

    for param in parameter_list:
        param.grad = None

# Step 71 - compute_batch_training_loss
def compute_batch_training_loss(src_batch, tgt_batch, model_params, config):
    """One teacher-forced forward pass -> label-smoothed KL loss averaged over non-pad tokens.

    model_params (read only; the same dict run_transformer_forward takes):
      src_embedding, tgt_embedding, output_projection, encoder_layers, decoder_layers
    config keys:
      pad_id, start_id, vocab_size, smoothing, num_heads
    """
    # TODO: shift targets right, run the forward pass, build smoothed targets, and average the KL loss over non-pad tokens.
    # Step 1: Read configuration
    pad_id = config["pad_id"]
    start_id = config["start_id"]
    vocab_size = config["vocab_size"]
    smoothing = config["smoothing"]
    num_heads = config["num_heads"]

    # Step 2: Shift target tokens right for teacher forcing
    decoder_input = shift_targets_right_with_start_token(
        tgt_batch, start_id
    )

    # Step 3: Run Transformer forward pass
    log_probabilities = run_transformer_forward(
        src_batch,
        decoder_input,
        model_params,
        num_heads,
        pad_id
    )

    # Step 4: Build uniform smoothing distribution
    smoothed_distribution = build_uniform_smoothing_distribution(
        log_probabilities.shape,
        vocab_size,
        smoothing
    )

    # Match device and dtype
    smoothed_distribution = smoothed_distribution.to(
        device=log_probabilities.device,
        dtype=log_probabilities.dtype
    )

    # Step 5: Set confidence on gold tokens
    confidence = 1.0 - smoothing

    smoothed_distribution = set_confidence_on_gold_tokens(
        smoothed_distribution,
        tgt_batch,
        confidence
    )

    # Step 6: Zero padding column and padding rows
    smoothed_distribution = zero_pad_column_and_pad_token_rows(
        smoothed_distribution,
        tgt_batch,
        pad_id
    )

    # Step 7: Compute total label-smoothed KL loss
    total_loss = compute_label_smoothed_kl_loss(
        log_probabilities,
        smoothed_distribution
    )

    # Step 8: Average loss over non-padding tokens
    average_loss = average_loss_over_non_pad_tokens(
        total_loss,
        tgt_batch,
        pad_id
    )

    return average_loss

# Step 72 - run_training_step_with_backprop
import torch

def run_training_step_with_backprop(src_batch, tgt_batch, parameter_list, model_params, optimizer_state, step_number, config):
    """Run one training iteration: zero grads, forward, backward, Noam LR, Adam step.

    Returns the scalar loss value for the step as a Python float.
    """
    # TODO: zero grads, compute loss, backward, look up Noam LR, apply Adam step


    # Step 1: Clear previous gradients
    zero_all_parameter_gradients(parameter_list)

    # Step 2: Compute training loss
    loss = compute_batch_training_loss(
        src_batch,
        tgt_batch,
        model_params,
        config
    )

    # Step 3: Backpropagation
    loss.backward()

    # Step 4: Compute Noam learning rate
    learning_rate = compute_noam_learning_rate(
        step_number,
        config["d_model"],
        config["warmup_steps"]
    )

    # Step 5: Apply Adam optimizer update
    apply_adam_step_to_all_parameters(
        parameter_list,
        optimizer_state,
        learning_rate,
        beta1=config.get("beta1", 0.9),
        beta2=config.get("beta2", 0.98),
        epsilon=config.get("epsilon", 1e-9)
    )

    # Step 6: Return loss as Python float
    return float(loss.item())

# Step 73 - run_training_loop_for_steps
def run_training_loop_for_steps(batches, parameter_list, model_params, optimizer_state, num_steps, config):
    """Run num_steps training iterations, cycling through batches, and return per-step losses."""
    # TODO: iterate for num_steps steps, calling run_training_step_with_backprop each time

    losses = []

    for step in range(1, num_steps + 1):
        # Cycle through batches
        batch_index = (step - 1) % len(batches)
        src_batch, tgt_batch = batches[batch_index]

        # Run one training step
        loss = run_training_step_with_backprop(
            src_batch,
            tgt_batch,
            parameter_list,
            model_params,
            optimizer_state,
            step,
            config
        )

        # Store loss as Python float
        losses.append(float(loss))

    return losses

# Step 74 - pick_next_token_by_argmax
import torch

def pick_next_token_by_argmax(final_step_logits):
    """Greedy: return argmax token id per batch row.

    final_step_logits: FloatTensor of shape (batch, vocab_size)
    returns: LongTensor of shape (batch,)
    """
    # TODO: pick the next greedy token id by taking the argmax over the vocab axis
    return torch.argmax(final_step_logits, dim=-1)

# Step 75 - compute_length_penalty
def compute_length_penalty(sequence_length, alpha):
    # TODO: return the Google NMT length penalty for the given sequence_length and alpha.
    return float(((5.0 + sequence_length) / 6.0) ** alpha)

# Step 76 - compute_candidate_scores
import torch

def compute_candidate_scores(beam_scores, next_token_log_probs):
    # TODO: add each beam's running log-prob to its row of next-token log probs.
    return beam_scores.unsqueeze(1) + next_token_log_probs

# Step 77 - select_top_k_candidates
import torch

def select_top_k_candidates(candidate_scores, k):
    # TODO: pick the top k (beam_index, token_id, score) triples from candidate_scores

    # Step 1: Get vocabulary size
    vocab_size = candidate_scores.shape[1]

    # Step 2: Flatten candidate scores
    flat_scores = candidate_scores.reshape(-1)

    # Step 3: Select top k scores and indices
    scores, flat_indices = torch.topk(
        flat_scores, k, largest=True, sorted=True
    )

    # Step 4: Convert flat indices to beam and token indices
    beam_indices = flat_indices // vocab_size
    token_ids = flat_indices % vocab_size

    # Step 5: Return selected candidates
    return {
        "beam_indices": beam_indices,
        "token_ids": token_ids,
        "scores": scores
    }

# Step 78 - append_tokens_to_beam_sequences
import torch

def append_tokens_to_beam_sequences(beam_sequences, beam_indices, token_ids):
    # TODO: gather parent beam rows and append the new token ids as the last column
    # Step 1: Gather selected parent beam sequences
    selected_beams = beam_sequences[beam_indices]

    # Step 2: Convert token IDs into a column
    new_tokens = token_ids.unsqueeze(1)

    # Step 3: Append new tokens to selected beams
    updated_sequences = torch.cat(
        [selected_beams, new_tokens],
        dim=1
    )

    return updated_sequences

# Step 79 - mark_finished_beams
import torch

def mark_finished_beams(token_ids, finished_flags, end_token_id):
    # TODO: return updated boolean finished flags for each beam given the new token ids
    return finished_flags | (token_ids == end_token_id)

# Step 80 - select_best_finished_beam
def select_best_finished_beam(finished_sequences, finished_scores, alpha):
    # TODO: return the finished beam with the highest length-penalized score
    """Return the finished beam with the highest length-penalized score."""

    best_score = float("-inf")
    best_sequence = None

    for sequence, score in zip(finished_sequences, finished_scores):
        # Step 1: Get sequence length
        sequence_length = len(sequence)

        # Step 2: Compute length penalty
        length_penalty = compute_length_penalty(
            sequence_length, alpha
        )

        # Step 3: Normalize beam score
        normalized_score = float(score) / length_penalty

        # Step 4: Select the best beam
        if normalized_score > best_score:
            best_score = normalized_score
            best_sequence = sequence

    return {
        "sequence": best_sequence,
        "score": best_score
    }

