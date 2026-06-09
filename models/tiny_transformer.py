import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TinyConfig:
    vocab_size: int = 32000
    max_seq_len: int = 512
    hidden_size: int = 256
    num_layers: int = 2
    num_heads: int = 4
    dtype: torch.dtype = torch.float16

#因果自注意力
class CausalSelfAttention(nn.Module):
    def __init__(self, config: TinyConfig):
        super().__init__()
        assert config.hidden_size % config.num_heads == 0
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_size // config.num_heads
         # 三个投影层：Query, Key, Value
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
    #张量形状变换
    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C] -> [B, H, T, D]
        B, T, C = x.shape
        x = x.view(B, T, self.num_heads, self.head_dim)
        return x.permute(0, 2, 1, 3).contiguous()

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, T, D] -> [B, T, C]
        B, H, T, D = x.shape
        x = x.permute(0, 2, 1, 3).contiguous()
        return x.view(B, T, H * D)
    #普通前向传播（无KV Cache）
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full-sequence causal attention without KV cache.
        x: [B, T, C]
        """
        B, T, C = x.shape
        # 1. 投影到Q, K, V空间
        q = self._split_heads(self.q_proj(x))  # [B, H, T, D]
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))
        # 2. 计算注意力分数
        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B,H,T,T]
        #    ↑ [B,H,T,D] × [B,H,D,T] = [B,H,T,T]
        #  每个token对所有token的注意力分数
        
        # 3. 应用因果掩码（防止看到未来）
        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
        )
        att = att.masked_fill(causal_mask, float("-inf"))
        #            [
        #      [score(Q1,K1), score(Q1,K2), score(Q1,K3)],
        #      [score(Q2,K1), score(Q2,K2), score(Q2,K3)],
        #      [score(Q3,K1), score(Q3,K2), score(Q3,K3)]
        #    ]

        # 3. 应用因果掩码:
        #    [
        #      [score,   -∞,     -∞],   ← token1只能看自己
        #      [score, score,    -∞],   ← token2能看token1和自己
        #      [score, score, score]    ← token3能看所有
        
        
        # 4. Softmax归一化
        att = torch.softmax(att, dim=-1)
        # 5. 加权求和Value
        y = torch.matmul(att, v)  # [B,H,T,D]
         # 6. 合并多头 + 输出投影
        y = self._merge_heads(y)
        y = self.out_proj(y)
        return y
    #带KV Cache的前向传播（关键！）
    def forward_with_kv_cache(
        self,
        x: torch.Tensor,
        past_k: Optional[torch.Tensor] = None,
        past_v: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single-step or short-step attention with KV cache.

        x: [B, T_new, C]  ← 只有新token
        past_k: [B, H, T_past, D] or None ← 历史Key缓存
        past_v: [B, H, T_past, D] or None  ← 历史Value缓存

        Returns:
            y: [B, T_new, C]  ← 输出
            k_cat: [B, H, T_total, D] ← 更新后的Key缓存
            v_cat: [B, H, T_total, D]  ← 更新后的Value缓存
        """
        # 1. 只计算新token的Q, K, V
        q = self._split_heads(self.q_proj(x))  # [B,H,T_new,D]
        k_new = self._split_heads(self.k_proj(x))
        v_new = self._split_heads(self.v_proj(x))
        # 2. 关键：拼接历史缓存
        if past_k is None:
            # Prefill阶段：没有历史缓存【关键】
            k_cat = k_new
            v_cat = v_new
        else:
             # Decode阶段：拼接历史 + 新的【关键】
            k_cat = torch.cat([past_k, k_new], dim=2)
            v_cat = torch.cat([past_v, v_new], dim=2)

        # q attends to all cached keys
        # 3. 计算注意力（只对新token计算）
        # q: [B, H, T_new, D]
        # k_cat: [B, H, T_total, D]
        # 注意：这里没有因果掩码！因为k_cat已经包含了所有历史
        att = torch.matmul(q, k_cat.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # [B,H,T_new,D] × [B,H,D,T_total] = [B,H,T_new,T_total]
        att = torch.softmax(att, dim=-1)
        # 4. 加权求和
        y = torch.matmul(att, v_cat)  # [B,H,T_new,D]
        y = self._merge_heads(y) # [B, T_new, C]
        y = self.out_proj(y)
        # 5. 返回输出 + 更新后的缓存
        return y, k_cat, v_cat


class MLP(nn.Module):
    def __init__(self, config: TinyConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, 4 * config.hidden_size, bias=False)
        self.fc2 = nn.Linear(4 * config.hidden_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, config: TinyConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.hidden_size)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.hidden_size)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

    def forward_with_kv_cache(
        self,
        x: torch.Tensor,
        past_k: Optional[torch.Tensor] = None,
        past_v: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_out, k_cat, v_cat = self.attn.forward_with_kv_cache(
            self.ln1(x), past_k=past_k, past_v=past_v
        )
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x, k_cat, v_cat


class TinyTransformer(nn.Module):
    def __init__(self, config: TinyConfig):
        super().__init__()
        self.config = config
        # 词嵌入层
        self.token_emb = nn.Embedding(config.vocab_size, config.hidden_size)
        # 位置嵌入层
        self.pos_emb = nn.Embedding(config.max_seq_len, config.hidden_size)
        # 多个Transformer块堆叠
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.num_layers)]
        )
        self.ln_f = nn.LayerNorm(config.hidden_size)# 最终LayerNorm
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)# 语言模型头（输出词汇表概率）

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        input_ids: [B, T]  ← token ID序列
        returns logits: [B, T, vocab_size]  ← 每个位置的词汇表分数
        """
        B, T = input_ids.shape
        device = input_ids.device

        pos = torch.arange(T, device=device).unsqueeze(0)  # [1, T]
        x = self.token_emb(input_ids) + self.pos_emb(pos)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits

    def init_kv_cache(self):
        return [None for _ in range(self.config.num_layers)]

    def forward_prefill_with_kv_cache(
        self, input_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Prefill by feeding the full prompt once and building KV cache.
        Returns:
            logits: [B, T, vocab]
            kv_cache: list of (k, v) for each layer
        """
        B, T = input_ids.shape
        device = input_ids.device

        pos = torch.arange(T, device=device).unsqueeze(0)
        x = self.token_emb(input_ids) + self.pos_emb(pos)

        kv_cache = []
        for block in self.blocks:
            x, k, v = block.forward_with_kv_cache(x, past_k=None, past_v=None)
            kv_cache.append((k, v))

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits, kv_cache

    def forward_decode_with_kv_cache(
        self,
        input_ids: torch.Tensor,
        kv_cache: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
        start_pos: int,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Decode new tokens using existing KV cache.

        input_ids: [B, T_new]
        kv_cache: per-layer cached (k,v), or None
        start_pos: absolute starting position of input_ids in the sequence

        returns:
            logits: [B, T_new, vocab]
            new_kv_cache
        """
        B, T_new = input_ids.shape
        device = input_ids.device

        pos = torch.arange(start_pos, start_pos + T_new, device=device).unsqueeze(0)
        x = self.token_emb(input_ids) + self.pos_emb(pos)

        new_cache = []
        for i, block in enumerate(self.blocks):
            past = kv_cache[i]
            if past is None:
                past_k, past_v = None, None
            else:
                past_k, past_v = past

            x, k_cat, v_cat = block.forward_with_kv_cache(
                x, past_k=past_k, past_v=past_v
            )
            new_cache.append((k_cat, v_cat))

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits, new_cache
