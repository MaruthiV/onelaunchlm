"""
OneLaunchLM — Tokenizer Utilities
Thin wrapper around the Qwen3 tokenizer for prompt encoding/decoding.
"""

import torch


class TokenizerWrapper:
    """Lightweight tokenizer wrapper for OneLaunchLM."""

    def __init__(self, model_name="Qwen/Qwen3-0.6B"):
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        self.eos_token_id = self.tokenizer.eos_token_id
        self.vocab_size = self.tokenizer.vocab_size

        # Print key token info
        print(f"Tokenizer loaded: vocab_size={self.vocab_size}, "
              f"eos_id={self.eos_token_id}")

    def encode(self, text, add_special_tokens=True):
        """Encode text to token IDs (list of ints)."""
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, token_ids, skip_special_tokens=True):
        """Decode token IDs to text."""
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def encode_to_tensor(self, text, device="cuda", dtype=torch.int32):
        """Encode text and return as a GPU tensor."""
        ids = self.encode(text)
        return torch.tensor(ids, dtype=dtype, device=device)

    def prepare_prompt(self, text, max_seq_len=2048, device="cuda"):
        """
        Encode prompt and prepare token buffer for generation.

        Returns:
            token_buffer: [max_seq_len] int32 tensor with prompt tokens at start
            prompt_len: number of prompt tokens
        """
        ids = self.encode(text)
        prompt_len = len(ids)

        if prompt_len >= max_seq_len:
            raise ValueError(
                f"Prompt length ({prompt_len}) >= max_seq_len ({max_seq_len})"
            )

        token_buffer = torch.zeros(max_seq_len, dtype=torch.int32, device=device)
        token_buffer[:prompt_len] = torch.tensor(ids, dtype=torch.int32)

        return token_buffer, prompt_len

    def decode_generated(self, token_buffer, prompt_len, total_len):
        """Decode only the generated portion of the token buffer."""
        generated_ids = token_buffer[prompt_len:total_len].cpu().tolist()
        return self.decode(generated_ids)

    def decode_full(self, token_buffer, total_len):
        """Decode the full sequence (prompt + generated)."""
        all_ids = token_buffer[:total_len].cpu().tolist()
        return self.decode(all_ids)
