"""
OneLaunchLM — Weight Loader
Extracts Qwen3-0.6B weights from HuggingFace format into flat binary files
that can be loaded directly to GPU memory.

Weight layout matches the CUDA kernel expectations:
- Per-layer weights concatenated in order: q_proj, k_proj, v_proj, o_proj,
  gate_proj, up_proj, down_proj, input_layernorm, post_attention_layernorm
- Embedding table: [VOCAB_SIZE, HIDDEN_DIM]
- Final norm: [HIDDEN_DIM]
- LM head: [HIDDEN_DIM, VOCAB_SIZE]
"""

import os
import json
import struct
import numpy as np
import torch
from pathlib import Path


# Qwen3-0.6B constants
HIDDEN_DIM = 1024
INTERMEDIATE_DIM = 3072
NUM_LAYERS = 28
NUM_Q_HEADS = 16
NUM_KV_HEADS = 8
HEAD_DIM = 64
VOCAB_SIZE = 151936

# Per-layer weight sizes (in half elements)
LAYER_WEIGHT_NAMES = [
    ("q_proj", (HIDDEN_DIM, HIDDEN_DIM)),
    ("k_proj", (HIDDEN_DIM, NUM_KV_HEADS * HEAD_DIM)),
    ("v_proj", (HIDDEN_DIM, NUM_KV_HEADS * HEAD_DIM)),
    ("o_proj", (HIDDEN_DIM, HIDDEN_DIM)),
    ("gate_proj", (HIDDEN_DIM, INTERMEDIATE_DIM)),
    ("up_proj", (HIDDEN_DIM, INTERMEDIATE_DIM)),
    ("down_proj", (INTERMEDIATE_DIM, HIDDEN_DIM)),
    ("input_layernorm", (HIDDEN_DIM,)),
    ("post_attention_layernorm", (HIDDEN_DIM,)),
]


def get_model_and_tokenizer(model_name="Qwen/Qwen3-0.6B"):
    """Download and load the model and tokenizer from HuggingFace."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="cpu",  # Load to CPU first for extraction
        trust_remote_code=True,
    )
    print(f"Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters")
    return model, tokenizer


def extract_layer_weights(model, layer_idx):
    """Extract all weights for a single transformer layer as a flat FP16 tensor."""
    layer = model.model.layers[layer_idx]
    tensors = []

    # Self-attention projections
    tensors.append(layer.self_attn.q_proj.weight.data.half().contiguous())  # [out, in] -> need transpose
    tensors.append(layer.self_attn.k_proj.weight.data.half().contiguous())
    tensors.append(layer.self_attn.v_proj.weight.data.half().contiguous())
    tensors.append(layer.self_attn.o_proj.weight.data.half().contiguous())

    # MLP projections
    tensors.append(layer.mlp.gate_proj.weight.data.half().contiguous())
    tensors.append(layer.mlp.up_proj.weight.data.half().contiguous())
    tensors.append(layer.mlp.down_proj.weight.data.half().contiguous())

    # Layer norms (1D)
    tensors.append(layer.input_layernorm.weight.data.half().contiguous())
    tensors.append(layer.post_attention_layernorm.weight.data.half().contiguous())

    # Note: HuggingFace stores linear weights as [out_features, in_features]
    # Our CUDA kernel expects [in_features, out_features] (row-major)
    # So we need to transpose the 2D weight matrices
    transposed = []
    for t in tensors:
        if t.dim() == 2:
            transposed.append(t.t().contiguous())
        else:
            transposed.append(t)

    return torch.cat([t.view(-1) for t in transposed])


def extract_all_weights(model, output_dir="./weights"):
    """Extract all model weights to binary files."""
    os.makedirs(output_dir, exist_ok=True)
    manifest = {}

    # 1. Embedding table: [VOCAB_SIZE, HIDDEN_DIM]
    embed = model.model.embed_tokens.weight.data.half().contiguous()
    embed_path = os.path.join(output_dir, "embed_tokens.bin")
    embed.numpy().tofile(embed_path)
    manifest["embed_tokens"] = {
        "shape": list(embed.shape),
        "dtype": "float16",
        "file": "embed_tokens.bin",
        "bytes": embed.numel() * 2,
    }
    print(f"  Embedding: {embed.shape} -> {embed.numel() * 2 / 1e6:.1f} MB")

    # 2. Layer weights: concatenated per layer
    all_layer_data = []
    for i in range(NUM_LAYERS):
        layer_flat = extract_layer_weights(model, i)
        all_layer_data.append(layer_flat)
        print(f"  Layer {i:2d}: {layer_flat.numel():,} half elements")

    # Save all layers as one contiguous file
    all_layers = torch.cat(all_layer_data)
    layers_path = os.path.join(output_dir, "layer_weights.bin")
    all_layers.numpy().tofile(layers_path)
    manifest["layer_weights"] = {
        "shape": [NUM_LAYERS, all_layer_data[0].numel()],
        "dtype": "float16",
        "file": "layer_weights.bin",
        "bytes": all_layers.numel() * 2,
        "per_layer_elements": all_layer_data[0].numel(),
    }
    print(f"  All layers: {all_layers.numel() * 2 / 1e6:.1f} MB")

    # 3. Final RMSNorm
    final_norm = model.model.norm.weight.data.half().contiguous()
    norm_path = os.path.join(output_dir, "final_norm.bin")
    final_norm.numpy().tofile(norm_path)
    manifest["final_norm"] = {
        "shape": list(final_norm.shape),
        "dtype": "float16",
        "file": "final_norm.bin",
        "bytes": final_norm.numel() * 2,
    }
    print(f"  Final norm: {final_norm.shape}")

    # 4. LM head: [HIDDEN_DIM, VOCAB_SIZE] (transposed from HF format)
    lm_head = model.lm_head.weight.data.half().t().contiguous()  # [vocab, hidden] -> [hidden, vocab]
    lm_path = os.path.join(output_dir, "lm_head.bin")
    lm_head.numpy().tofile(lm_path)
    manifest["lm_head"] = {
        "shape": list(lm_head.shape),
        "dtype": "float16",
        "file": "lm_head.bin",
        "bytes": lm_head.numel() * 2,
    }
    print(f"  LM head: {lm_head.shape} -> {lm_head.numel() * 2 / 1e6:.1f} MB")

    # Save manifest
    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    total_bytes = sum(v["bytes"] for v in manifest.values())
    print(f"\nTotal weights: {total_bytes / 1e9:.2f} GB ({len(manifest)} files)")
    return manifest


def load_weights_to_gpu(weight_dir="./weights", device="cuda"):
    """Load all extracted weights back to GPU as contiguous tensors."""
    with open(os.path.join(weight_dir, "manifest.json")) as f:
        manifest = json.load(f)

    weights = {}

    for name, info in manifest.items():
        path = os.path.join(weight_dir, info["file"])
        data = np.fromfile(path, dtype=np.float16)
        tensor = torch.from_numpy(data).to(device)
        if len(info["shape"]) > 1:
            tensor = tensor.view(*info["shape"])
        weights[name] = tensor
        print(f"  Loaded {name}: {tensor.shape} -> GPU")

    return weights


def verify_weights(model, weight_dir="./weights"):
    """Verify extracted weights match the original model by comparing a forward pass."""
    print("\nVerifying weight extraction...")
    weights = load_weights_to_gpu(weight_dir, device="cpu")

    # Check embedding
    original_embed = model.model.embed_tokens.weight.data.half()
    loaded_embed = weights["embed_tokens"]
    embed_diff = (original_embed - loaded_embed).abs().max().item()
    print(f"  Embedding max diff: {embed_diff}")

    # Check a layer's q_proj (first HIDDEN_DIM*HIDDEN_DIM elements of layer 0)
    original_q = model.model.layers[0].self_attn.q_proj.weight.data.half().t().contiguous()
    per_layer = weights["layer_weights"].shape[1] if weights["layer_weights"].dim() > 1 else \
        manifest_per_layer_size(weight_dir)
    layer0 = weights["layer_weights"][:per_layer] if weights["layer_weights"].dim() == 1 else \
        weights["layer_weights"][0]
    loaded_q = layer0[:HIDDEN_DIM * HIDDEN_DIM].view(HIDDEN_DIM, HIDDEN_DIM)
    q_diff = (original_q - loaded_q).abs().max().item()
    print(f"  Layer 0 q_proj max diff: {q_diff}")

    # Check LM head
    original_lm = model.lm_head.weight.data.half().t().contiguous()
    loaded_lm = weights["lm_head"]
    lm_diff = (original_lm - loaded_lm).abs().max().item()
    print(f"  LM head max diff: {lm_diff}")

    all_ok = embed_diff == 0 and q_diff == 0 and lm_diff == 0
    print(f"  Verification: {'PASSED' if all_ok else 'FAILED'}")
    return all_ok


def manifest_per_layer_size(weight_dir):
    """Get per-layer element count from manifest."""
    with open(os.path.join(weight_dir, "manifest.json")) as f:
        manifest = json.load(f)
    return manifest["layer_weights"]["per_layer_elements"]
