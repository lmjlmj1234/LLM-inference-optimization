## V2是预分配缓存
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.tiny_transformer import TinyConfig


class CausalSelfAttentionV2(nn.Module):
    def __init__(self, config: TinyConfig):
        super().__init__()
        assert config.hidden_size % config.num_heads == 0

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_size // config.num_heads

        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # [B, T, C] -> [B, H, T, D]
        B, T, C = x.shape
        x = x.view(B, T, self.num_heads, self.head_dim)
        return x.permute(0, 2, 1, 3).contiguous()

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        # [B, H, T, D] -> [B, T, C]
        B, H, T, D = x.shape
        x = x.permute(0, 2, 1, 3).contiguous()
        return x.view(B, T, H * D)

    def forward_prefill(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Full prompt attention. Does NOT write to preallocated cache.
        Returns:
            out: [B, T, C]
            k:   [B, H, T, D]
            v:   [B, H, T, D]
        """
        B, T, C = x.shape

        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        att = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        att = att.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        att = F.softmax(att, dim=-1)

        out = torch.matmul(att, v)
        out = self._merge_heads(out)
        out = self.out_proj(out)

        return out, k, v

    def forward_decode(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        start_pos: int,
    ) -> torch.Tensor:
        """
        Decode fast path.
        Assumes:
            x: [B, 1, C]
            k_cache/v_cache: [B, H, max_seq_len, D]
        Writes current token KV into cache in-place, then attends to [:start_pos+1].
        Returns:
            out: [B, 1, C]
        """
        B, T, C = x.shape
        assert T == 1, f"forward_decode expects T=1, got T={T}"

        q = self._split_heads(self.q_proj(x))   # [B, H, 1, D]
        k = self._split_heads(self.k_proj(x))   # [B, H, 1, D]
        v = self._split_heads(self.v_proj(x))   # [B, H, 1, D]

        end_pos = start_pos + 1
        k_cache[:, :, start_pos:end_pos, :] = k
        v_cache[:, :, start_pos:end_pos, :] = v

        k_full = k_cache[:, :, :end_pos, :]
        v_full = v_cache[:, :, :end_pos, :]

        att = torch.matmul(q, k_full.transpose(-2, -1)) / (self.head_dim ** 0.5)
        att = F.softmax(att, dim=-1)

        out = torch.matmul(att, v_full)
        out = self._merge_heads(out)
        out = self.out_proj(out)
        return out


class MLPV2(nn.Module):
    def __init__(self, config: TinyConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, 4 * config.hidden_size, bias=False)
        self.fc2 = nn.Linear(4 * config.hidden_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class TransformerBlockV2(nn.Module):
    def __init__(self, config: TinyConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.hidden_size)
        self.attn = CausalSelfAttentionV2(config)
        self.ln2 = nn.LayerNorm(config.hidden_size)
        self.mlp = MLPV2(config)

    def forward_prefill(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.ln1(x)
        attn_out, k, v = self.attn.forward_prefill(h)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x, k, v

    def forward_decode(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        start_pos: int,
    ) -> torch.Tensor:
        h = self.ln1(x)
        attn_out = self.attn.forward_decode(
            h,
            k_cache=k_cache,
            v_cache=v_cache,
            start_pos=start_pos,
        )
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x


class TinyTransformerV2(nn.Module):
    def __init__(self, config: TinyConfig):
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.hidden_size)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.hidden_size)

        self.layers = nn.ModuleList(
            [TransformerBlockV2(config) for _ in range(config.num_layers)]
        )

        self.ln_f = nn.LayerNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def init_kv_cache(
        self,
        batch_size: int,
        max_seq_len: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        if max_seq_len is None:
            max_seq_len = self.config.max_seq_len
        if device is None:
            device = self.token_emb.weight.device
        if dtype is None:
            dtype = self.token_emb.weight.dtype

        head_dim = self.config.hidden_size // self.config.num_heads

        kv_cache = []
        for _ in range(self.config.num_layers):
            k_cache = torch.empty(
                batch_size,
                self.config.num_heads,
                max_seq_len,
                head_dim,
                device=device,
                dtype=dtype,
            )
            v_cache = torch.empty(
                batch_size,
                self.config.num_heads,
                max_seq_len,
                head_dim,
                device=device,
                dtype=dtype,
            )
            kv_cache.append((k_cache, v_cache))
        return kv_cache

    def forward_prefill(
        self,
        input_ids: torch.Tensor,
        kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Prefill full prompt.
        If kv_cache is provided, copy computed K/V into cache[:, :, start_pos:start_pos+T, :].
        Otherwise, return freshly computed per-layer K/V.
        """
        B, T = input_ids.shape
        device = input_ids.device

        pos = torch.arange(start_pos, start_pos + T, device=device).unsqueeze(0)
        x = self.token_emb(input_ids) + self.pos_emb(pos)

        new_cache = []

        for i, layer in enumerate(self.layers):
            x, k, v = layer.forward_prefill(x)

            if kv_cache is not None:
                k_cache, v_cache = kv_cache[i]
                end_pos = start_pos + T
                k_cache[:, :, start_pos:end_pos, :].copy_(k)
                v_cache[:, :, start_pos:end_pos, :].copy_(v)
                new_cache.append((k_cache, v_cache))
            else:
                new_cache.append((k, v))

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits, new_cache

    def forward_decode(
        self,
        input_ids: torch.Tensor,
        kv_cache: List[Tuple[torch.Tensor, torch.Tensor]],
        start_pos: int,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Decode one or more tokens with cache.
        Fast path is intended for T=1.
        """
        B, T = input_ids.shape
        device = input_ids.device

        pos = torch.arange(start_pos, start_pos + T, device=device).unsqueeze(0)
        x = self.token_emb(input_ids) + self.pos_emb(pos)

        if T == 1:
            for i, layer in enumerate(self.layers):
                k_cache, v_cache = kv_cache[i]
                x = layer.forward_decode(
                    x,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    start_pos=start_pos,
                )
        else:
            # fallback: multiple new tokens, still reuse prefill path and then copy into cache
            for i, layer in enumerate(self.layers):
                x, k, v = layer.forward_prefill(x)
                k_cache, v_cache = kv_cache[i]
                end_pos = start_pos + T
                k_cache[:, :, start_pos:end_pos, :].copy_(k)
                v_cache[:, :, start_pos:end_pos, :].copy_(v)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits, kv_cache

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        start_pos: int = 0,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Backward-compatible wrapper:
        - no kv_cache => prefill without external cache
        - with kv_cache and start_pos==0 => prefill into given cache
        - with kv_cache and start_pos>0 => decode with cache
        """
        if kv_cache is None:
            return self.forward_prefill(input_ids, kv_cache=None, start_pos=start_pos)

        if start_pos == 0:
            return self.forward_prefill(input_ids, kv_cache=kv_cache, start_pos=start_pos)

        return self.forward_decode(input_ids, kv_cache=kv_cache, start_pos=start_pos)
