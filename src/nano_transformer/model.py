from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .inference.kv_cache import KVCache
from .moe import MoESwiGLU

class Linear(nn.Module):
    def __init__(
            self, 
            in_features: int, 
            out_features: int, 
            device: torch.device | None = None, 
            dtype: torch.dtype | None = None,
        ):
        super().__init__()
        self.W = nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype))
        std = math.sqrt(2/(in_features+out_features))
        nn.init.trunc_normal_(self.W, mean=0.0, std=std, a=-3*std, b=3*std)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x @ self.W.T
        return x


class MergedQKVProjection(nn.Module):
    def __init__(
            self,
            in_features: int,
            q_out_features: int,
            k_out_features: int,
            v_out_features: int,
            device: torch.device | None = None,
            dtype: torch.dtype | None = None,
        ):
        super().__init__()
        self.q_out_features = q_out_features
        self.k_out_features = k_out_features
        self.v_out_features = v_out_features
        total_out_features = q_out_features + k_out_features + v_out_features
        self.W = nn.Parameter(torch.empty((total_out_features, in_features), device=device, dtype=dtype))
        std = math.sqrt(2 / (in_features + total_out_features))
        nn.init.trunc_normal_(self.W, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        projected = x @ self.W.T
        return torch.split(
            projected,
            (self.q_out_features, self.k_out_features, self.v_out_features),
            dim=-1,
        )

    def split_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch.split(
            self.W,
            (self.q_out_features, self.k_out_features, self.v_out_features),
            dim=0,
        )


class Embedding(nn.Module):
    def __init__(
            self, 
            num_embeddings: int, 
            embedding_dim: int, 
            device: torch.device | None = None, 
            dtype: torch.dtype | None = None,
            *,
            scale_by_sqrt: bool = False,
            init_std: float | None = None,
        ):
        super().__init__()
        self.W = nn.Parameter(torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype))
        self.embedding_dim = embedding_dim
        self.scale_by_sqrt = scale_by_sqrt
        std = init_std if init_std is not None else (0.5 / math.sqrt(max(embedding_dim, 1)))
        nn.init.trunc_normal_(self.W, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        ##### Solution 1 #####
        # embeddings = torch.index_select(self.W, dim=0, index=torch.flatten(token_ids)) # (B * T, D)
        # embeddings = embeddings.view(*token_ids.shape, -1) # (B, T, D)
        ##### Solution 2 #####
        embeddings = self.W[token_ids] # (B, T, D)
        if self.scale_by_sqrt:
            embeddings = embeddings * math.sqrt(self.embedding_dim)
        return embeddings


class RMSNorm(nn.Module):
    def __init__(
            self, 
            d_model: int, 
            eps: float = 1e-5, 
            device: torch.device | None = None, 
            dtype: torch.dtype | None = None,
        ):
        super().__init__()
        self.eps = eps
        self.W = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32) # (B1, B2, ..., Bn, D)
        rms = torch.sqrt((torch.mean(x**2, dim=-1, keepdim=True) + self.eps)) # (B1, B2, ..., Bn)
        x = x / rms # (B1, B2, ..., Bn, D)
        result = x * self.W # (B1, B2, ..., Bn, D)
        return result.to(in_dtype)


class SwiGLU(nn.Module):
    def __init__(
            self,
            d_model: int,
            d_ff: int,
            device: torch.device | None = None, 
            dtype: torch.dtype | None = None,
            *,
            zero_init_output: bool = False,
        ):
        super().__init__()
        self.W1 = nn.Parameter(torch.empty((d_ff, d_model), device=device, dtype=dtype))
        self.W3 = nn.Parameter(torch.empty((d_ff, d_model), device=device, dtype=dtype))
        self.W2 = nn.Parameter(torch.empty((d_model, d_ff), device=device, dtype=dtype))
        std = math.sqrt(2/(d_ff+d_model))
        nn.init.trunc_normal_(self.W1, mean=0.0, std=std, a=-3*std, b=3*std)
        nn.init.trunc_normal_(self.W3, mean=0.0, std=std, a=-3*std, b=3*std)
        if zero_init_output:
            nn.init.zeros_(self.W2)
        else:
            nn.init.trunc_normal_(self.W2, mean=0.0, std=std, a=-3*std, b=3*std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_1_x = x @ self.W1.T # (B, T, H)
        w_1_x_silu = w_1_x * torch.sigmoid(w_1_x) # (B, T, H)
        w_3_x = x @ self.W3.T # (B, T, H)
        result = w_1_x_silu * w_3_x # (B, T, H)
        result = result @ self.W2.T # (B, T, D)
        return result


class RotaryPositionalEmbedding(nn.Module):
    def __init__(
            self, 
            theta: float, 
            d_k: int, 
            max_seq_len: int, 
            device: torch.device | None = None,
            *,
            scaling_type: str | None = None,
            scaling_factor: float = 1.0,
            base_context_length: int | None = None,
        ):
        super().__init__()
        if d_k % 2 != 0:
            raise ValueError(f"RoPE requires an even head dimension, got d_k={d_k}.")
        if scaling_factor <= 0:
            raise ValueError(f"scaling_factor must be positive, got {scaling_factor}.")
        if scaling_type not in {None, "linear", "yarn"}:
            raise ValueError(f"Unsupported RoPE scaling_type {scaling_type!r}.")
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device
        self.scaling_type = scaling_type
        self.scaling_factor = scaling_factor
        self.base_context_length = base_context_length if base_context_length is not None else max_seq_len
        self.compute_rope_matrix()
    
    # ##### Solution 1 #####
    # def compute_rope_matrix(self):
    #     rope_matrix = []
    #     for i in range(self.max_seq_len):
    #         rope_matrix_i = []
    #         for k in range(1, self.d_k//2 + 1):
    #             theta_ik = i / (self.theta**((2*(k-1))/self.d_k))
    #             rope_matrix_i.append([math.cos(theta_ik), math.sin(theta_ik)])
    #         rope_matrix.append(rope_matrix_i)
    #     rope_matrix = torch.tensor(rope_matrix, device=self.device) # (max_seq_len, d_k/2, 2)
    #     self.register_buffer("rope_matrix", rope_matrix, persistent=False)

    # ##### Solution 2 #####
    # def compute_rope_matrix(self):
    #     exponent = 2 * (torch.arange(1, self.d_k//2 + 1) - 1) / self.d_k # (d_k/2)
    #     row = 1 / (self.theta ** exponent) # (d_k/2)
    #     column = torch.arange(self.max_seq_len, dtype=torch.float) # (max_seq_len)
    #     matrix = column.unsqueeze(1) @ row.unsqueeze(0) # (max_seq_len, d_k/2) 
    #     self.register_buffer("cos_matrix", torch.cos(matrix), persistent=False)
    #     self.register_buffer("sin_matrix", torch.sin(matrix), persistent=False)
    
    ##### Solution 3 #####
    def compute_rope_matrix(self):
        exponent = 2 * torch.arange(self.d_k // 2, device=self.device, dtype=torch.float32) / self.d_k
        row = 1 / (self.theta ** exponent) # (d_k/2)
        column = torch.arange(self.max_seq_len, device=self.device, dtype=torch.float32) # (max_seq_len)
        column = self._scale_positions(column)
        matrix = column.unsqueeze(1) * row.unsqueeze(0) # (max_seq_len, d_k/2)
        self.register_buffer("cos_matrix", torch.cos(matrix), persistent=False)
        self.register_buffer("sin_matrix", torch.sin(matrix), persistent=False)

    # ##### Solution 1 #####
    # def forward(
    #         self, 
    #         x: torch.Tensor, 
    #         token_positions: torch.Tensor,
    #     ) -> torch.Tensor:
    #     token_rope_matrix = self.rope_matrix[token_positions] # (seq_len, d_k/2, 2)
    #     token_rope_matrix_1 = token_rope_matrix.clone() # (seq_len, d_k/2, 2)
    #     token_rope_matrix_1[..., -1] = -token_rope_matrix_1[..., -1]
    #     token_rope_matrix_2 = token_rope_matrix.flip(-1) # (seq_len, d_k/2, 2)
    #     x = x.reshape(*x.shape[:-1], self.d_k // 2, 2) # (..., seq_len, d_k/2, 2)
    #     x1 = x * token_rope_matrix_1 # (..., seq_len, d_k/2, 2)
    #     x1 = x1.sum(dim=-1, keepdim=True) # (..., seq_len, d_k/2, 1)
    #     x2 = x * token_rope_matrix_2 # (..., seq_len, d_k/2, 2)
    #     x2 = x2.sum(dim=-1, keepdim=True) # (..., seq_len, d_k/2, 1)
    #     result = torch.cat([x1, x2], dim=-1) # (..., seq_len, d_k/2, 2)
    #     result = result.view(*result.shape[:-2], self.d_k) # (..., seq_len, d_k)
    #     return result
    
    # ##### Solution 2 #####
    # def forward(
    #         self, 
    #         x: torch.Tensor, 
    #         token_positions: torch.Tensor,
    #     ) -> torch.Tensor:
    #     token_cos_matrix = self.cos_matrix[token_positions] # (seq_len, d_k/2)
    #     token_sin_matrix = self.sin_matrix[token_positions] # (seq_len, d_k/2)
    #     result = torch.empty_like(x) # (..., seq_len, d_k)
    #     x_even = x[:,:,::2] # (..., seq_len, d_k/2)
    #     x_odd = x[:,:,1::2] # (..., seq_len, d_k/2)
    #     result_even = x_even * token_cos_matrix - x_odd * token_sin_matrix # (..., seq_len, d_k/2)
    #     result_old = x_even * token_sin_matrix + x_odd * token_cos_matrix # (..., seq_len, d_k/2)
    #     result[:,:,::2] = result_even
    #     result[:,:,1::2] = result_old
    #     return result
    
    ##### Solution 3 #####
    def forward(
            self, 
            x: torch.Tensor, 
            token_positions: torch.Tensor,
        ) -> torch.Tensor:
        token_positions = token_positions.to(self.cos_matrix.device)
        if token_positions.dtype.is_floating_point:
            token_positions = token_positions.round().to(torch.long)
        token_cos_matrix = self.cos_matrix[token_positions].to(device=x.device, dtype=x.dtype)
        token_sin_matrix = self.sin_matrix[token_positions].to(device=x.device, dtype=x.dtype)

        x = x.reshape(*x.shape[:-1], self.d_k // 2, 2) # (..., seq_len, d_k/2, 2)
        x_even = x[..., 0]
        x_odd = x[..., 1]
        result_even = x_even * token_cos_matrix - x_odd * token_sin_matrix
        result_odd = x_even * token_sin_matrix + x_odd * token_cos_matrix
        result = torch.stack((result_even, result_odd), dim=-1)
        result = result.reshape(*result.shape[:-2], self.d_k) # (..., seq_len, d_k)
        return result

    def _scale_positions(self, positions: torch.Tensor) -> torch.Tensor:
        if self.scaling_type is None or self.scaling_factor == 1.0:
            return positions
        if self.scaling_type == "linear":
            return positions / self.scaling_factor
        if self.scaling_type == "yarn":
            if self.base_context_length >= self.max_seq_len:
                return positions
            linear_scaled = positions / self.scaling_factor
            blend = ((positions - self.base_context_length) / max(self.max_seq_len - self.base_context_length, 1)).clamp(0.0, 1.0)
            return positions * (1.0 - blend) + linear_scaled * blend
        raise ValueError(f"Unsupported RoPE scaling_type {self.scaling_type!r}.")


class Softmax(nn.Module):
    def __init__(self, dim: int | None = None):
        super().__init__()
        self.dim = dim

    def forward(
            self, 
            x: torch.Tensor, 
        ) -> torch.Tensor:
        x_max = torch.max(x, dim=self.dim, keepdim=True).values
        x_normalized = x - x_max
        x_normalized_exp = torch.exp(x_normalized)
        x_normalized_exp_sum = torch.sum(x_normalized_exp, dim=self.dim, keepdim=True)
        x_softmax = x_normalized_exp / x_normalized_exp_sum 
        return x_softmax
    

def apply_logit_softcap(x: torch.Tensor, softcap: float | None) -> torch.Tensor:
    if softcap is None:
        return x
    return softcap * torch.tanh(x / softcap)


def apply_qk_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x_float = x.to(torch.float32)
    rms = torch.rsqrt(torch.mean(x_float.square(), dim=-1, keepdim=True) + eps)
    return (x_float * rms).to(dtype=x.dtype)


class ScaledDotProductAttention(nn.Module):
    def __init__(self, use_sdpa: bool = True, logit_softcap: float | None = None):
        super().__init__()
        self.softmax_module = Softmax(dim=-1)
        self.use_sdpa = use_sdpa and hasattr(F, "scaled_dot_product_attention")
        self.logit_softcap = logit_softcap

    def forward(
            self,
            Q: torch.Tensor, # (..., n, d_k)
            K: torch.Tensor, # (..., m, d_k)
            V: torch.Tensor, # (..., m, d_v)
            mask: torch.Tensor | None = None, # (n, m)
            is_causal: bool = False,
        ) -> torch.Tensor:
        if self.use_sdpa and self.logit_softcap is None:
            attn_mask = mask
            try:
                return F.scaled_dot_product_attention(
                    Q,
                    K,
                    V,
                    attn_mask=attn_mask,
                    dropout_p=0.0,
                    is_causal=is_causal and attn_mask is None,
                )
            except RuntimeError:
                # Fall back to the explicit implementation when a backend or dtype
                # combination does not support SDPA.
                pass

        d_k = K.size(-1)
        dot_product = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k) # (..., n, m)
        dot_product = apply_logit_softcap(dot_product, self.logit_softcap)
        if mask is None and is_causal:
            query_len = Q.size(-2)
            key_len = K.size(-2)
            mask = torch.ones(query_len, key_len, device=Q.device, dtype=torch.bool).tril()
        if mask is not None:
            dot_product = dot_product.masked_fill(~mask.bool(), float("-inf")) # (..., n, m)
        softmax = self.softmax_module(dot_product) # (..., n, m)
        output = softmax @ V # (..., n, d_v)
        return output
    

class MultiHeadSelfAttention(nn.Module):
    def __init__(
            self, 
            d_model: int, 
            num_heads: int,
            use_rope: bool,
            max_seq_len: int | None = None,
            theta: float | None = None,
            device: torch.device | None = None, 
            dtype: torch.dtype | None = None,
            *,
            num_kv_heads: int | None = None,
            use_qk_norm: bool = True,
            qk_norm_eps: float = 1e-6,
            logit_softcap: float | None = None,
            rope_scaling_type: str | None = None,
            rope_scaling_factor: float = 1.0,
            rope_base_context_length: int | None = None,
            attention_window_size: int | None = None,
            attention_global_tokens: int = 0,
            zero_init_output: bool = True,
        ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model must be divisible by num_heads, got d_model={d_model}, num_heads={num_heads}.")
        if num_kv_heads is None:
            num_kv_heads = num_heads
        if num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be positive, got {num_kv_heads}.")
        if num_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_heads must be divisible by num_kv_heads, got num_heads={num_heads}, num_kv_heads={num_kv_heads}."
            )
        if qk_norm_eps <= 0:
            raise ValueError(f"qk_norm_eps must be positive, got {qk_norm_eps}.")
        if attention_window_size is not None and attention_window_size <= 0:
            raise ValueError(f"attention_window_size must be positive when provided, got {attention_window_size}.")
        if attention_global_tokens < 0:
            raise ValueError(f"attention_global_tokens must be non-negative, got {attention_global_tokens}.")
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.use_rope = use_rope
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.d_k = d_model // num_heads
        self.d_v = d_model // num_heads
        self.q_per_kv = num_heads // num_kv_heads
        self.use_qk_norm = use_qk_norm
        self.qk_norm_eps = qk_norm_eps
        self.logit_softcap = logit_softcap
        self.attention_window_size = attention_window_size
        self.attention_global_tokens = attention_global_tokens

        self.WQKV = MergedQKVProjection(
            self.d_model,
            self.num_heads * self.d_k,
            self.num_kv_heads * self.d_k,
            self.num_kv_heads * self.d_v,
            device=device,
            dtype=dtype,
        )
        self.WO = Linear(self.num_heads * self.d_v, self.d_model, device=device, dtype=dtype)
        if zero_init_output:
            nn.init.zeros_(self.WO.W)
        self.attention_module = ScaledDotProductAttention(logit_softcap=logit_softcap)
        self.rope_module = None
        if self.use_rope:
            if self.max_seq_len is None or self.theta is None:
                raise ValueError("max_seq_len and theta must be provided when use_rope=True.")
            self.rope_module = RotaryPositionalEmbedding(
                theta=self.theta,
                d_k=self.d_k,
                max_seq_len=self.max_seq_len,
                device=device,
                scaling_type=rope_scaling_type,
                scaling_factor=rope_scaling_factor,
                base_context_length=rope_base_context_length,
            )

        if self.max_seq_len is not None:
            self.register_buffer(
                "causal_mask",
                torch.ones(self.max_seq_len, self.max_seq_len, device=device, dtype=torch.bool).tril(),
                persistent=False,
            )
        else:
            self.causal_mask = None

    def forward(
            self, 
            x: torch.Tensor, # (B, seq_len, d_model),
            token_positions: torch.Tensor | None = None,
            document_ids: torch.Tensor | None = None,
            kv_cache: KVCache | None = None,
            use_cache: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, KVCache]:
        B, seq_len = x.size(0), x.size(1)
        past_seq_len = kv_cache.get_seq_len() if kv_cache is not None else 0

        Q, K, V = self.WQKV(x) # (B, seq_len, qkv)
        Q = Q.view(B, seq_len, self.num_heads, self.d_k).transpose(1, 2) # (B, h, seq_len, d_k)
        K = K.view(B, seq_len, self.num_kv_heads, self.d_k).transpose(1, 2) # (B, h_kv, seq_len, d_k)
        V = V.view(B, seq_len, self.num_kv_heads, self.d_v).transpose(1, 2) # (B, h_kv, seq_len, d_v)

        if token_positions is None:
            token_positions = torch.arange(past_seq_len, past_seq_len + seq_len, device=x.device)

        if self.use_rope:
            Q = self.rope_module(Q, token_positions)
            K = self.rope_module(K, token_positions)
        if self.use_qk_norm:
            Q = apply_qk_norm(Q, eps=self.qk_norm_eps)
            K = apply_qk_norm(K, eps=self.qk_norm_eps)

        if kv_cache is not None:
            if use_cache:
                K, V = kv_cache.update(K, V)
                updated_cache = kv_cache
            else:
                K, V = kv_cache.append(K, V)
                updated_cache = kv_cache
        else:
            updated_cache = KVCache()
            if use_cache:
                K, V = updated_cache.update(K, V)

        expanded_K = self._expand_kv_heads(K)
        expanded_V = self._expand_kv_heads(V)
        key_seq_len = K.size(-2)
        use_is_causal = (
            past_seq_len == 0
            and token_positions.dim() == 1
            and key_seq_len == seq_len
            and torch.equal(token_positions, torch.arange(seq_len, device=token_positions.device))
            and document_ids is None
            and self.attention_window_size is None
            and self.attention_global_tokens == 0
        )
        if use_is_causal:
            mask = None
        else:
            causal = self._build_causal_mask(
                token_positions=token_positions,
                key_seq_len=key_seq_len,
                device=x.device,
                document_ids=document_ids,
            )
            mask = causal.unsqueeze(1) if causal.dim() == 3 else causal.unsqueeze(0).unsqueeze(0)

        attention = self.attention_module(Q, expanded_K, expanded_V, mask, is_causal=use_is_causal) # (B, h, seq_len, d_v)
        attention = attention.transpose(1, 2).reshape(B, seq_len, -1) # (B, seq_len, h * d_v)
        output = self.WO(attention) # (B, seq_len, d_model)
        if use_cache:
            return output, updated_cache
        return output

    def set_attention_window_size(self, attention_window_size: int | None) -> None:
        if attention_window_size is not None and attention_window_size <= 0:
            raise ValueError(
                f"attention_window_size must be positive when provided, got {attention_window_size}."
            )
        self.attention_window_size = attention_window_size

    def _build_causal_mask(
            self,
            token_positions: torch.Tensor,
            key_seq_len: int,
            device: torch.device,
            document_ids: torch.Tensor | None = None,
        ) -> torch.Tensor:
        key_positions = torch.arange(key_seq_len, device=device)
        if token_positions.dim() == 1:
            causal_mask = key_positions.unsqueeze(0) <= token_positions.unsqueeze(-1)
            if document_ids is None:
                return self._apply_local_global_constraints(causal_mask, token_positions, key_positions)
            if document_ids.ndim != 2:
                raise ValueError(f"document_ids must have shape (batch, seq_len), got {tuple(document_ids.shape)}.")
            if key_seq_len != document_ids.size(1):
                raise ValueError("document-aware masking currently requires full-sequence attention without past KV cache.")
            same_document = document_ids.unsqueeze(-1) == document_ids.unsqueeze(-2)
            return self._apply_local_global_constraints(
                same_document & causal_mask.unsqueeze(0),
                token_positions,
                key_positions,
                document_ids=document_ids,
            )
        if token_positions.dim() == 2:
            causal_mask = key_positions.view(1, 1, -1) <= token_positions.unsqueeze(-1)
            if document_ids is None:
                return self._apply_local_global_constraints(causal_mask, token_positions, key_positions)
            if document_ids.shape != token_positions.shape:
                raise ValueError(
                    f"document_ids must match token_positions shape, got {tuple(document_ids.shape)} "
                    f"and {tuple(token_positions.shape)}."
                )
            if key_seq_len != document_ids.size(1):
                raise ValueError("document-aware masking currently requires full-sequence attention without past KV cache.")
            same_document = document_ids.unsqueeze(-1) == document_ids.unsqueeze(-2)
            return self._apply_local_global_constraints(
                same_document & causal_mask,
                token_positions,
                key_positions,
                document_ids=document_ids,
            )
        raise ValueError(f"token_positions must have rank 1 or 2, got shape {tuple(token_positions.shape)}")

    def _expand_kv_heads(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_kv_heads == self.num_heads:
            return x
        return x.repeat_interleave(self.q_per_kv, dim=1)

    def _apply_local_global_constraints(
            self,
            allowed_mask: torch.Tensor,
            token_positions: torch.Tensor,
            key_positions: torch.Tensor,
            document_ids: torch.Tensor | None = None,
        ) -> torch.Tensor:
        if self.attention_window_size is None and self.attention_global_tokens == 0:
            return allowed_mask

        if token_positions.dim() == 1:
            relative_positions = token_positions.unsqueeze(-1) - key_positions.unsqueeze(0)
            local_mask = (
                torch.ones_like(relative_positions, dtype=torch.bool)
                if self.attention_window_size is None
                else relative_positions < self.attention_window_size
            )
            if document_ids is None:
                global_mask = (
                    torch.zeros_like(local_mask)
                    if self.attention_global_tokens == 0
                    else key_positions.unsqueeze(0) < self.attention_global_tokens
                )
                return allowed_mask & (local_mask | global_mask)

            same_document = document_ids.unsqueeze(-1) == document_ids.unsqueeze(-2)
            local_mask = local_mask.unsqueeze(0)
            global_mask = self._document_prefix_global_mask(same_document)
            return allowed_mask & (local_mask | global_mask)

        relative_positions = token_positions.unsqueeze(-1) - key_positions.view(1, 1, -1)
        local_mask = (
            torch.ones_like(relative_positions, dtype=torch.bool)
            if self.attention_window_size is None
            else relative_positions < self.attention_window_size
        )
        if document_ids is None:
            global_mask = (
                torch.zeros_like(local_mask)
                if self.attention_global_tokens == 0
                else key_positions.view(1, 1, -1) < self.attention_global_tokens
            )
            return allowed_mask & (local_mask | global_mask)

        same_document = document_ids.unsqueeze(-1) == document_ids.unsqueeze(-2)
        global_mask = self._document_prefix_global_mask(same_document)
        return allowed_mask & (local_mask | global_mask)

    def _document_prefix_global_mask(self, same_document: torch.Tensor) -> torch.Tensor:
        if self.attention_global_tokens == 0:
            return torch.zeros_like(same_document)
        document_prefix_rank = torch.cumsum(same_document.to(torch.int32), dim=-1)
        return same_document & (document_prefix_rank <= self.attention_global_tokens)

    def _load_from_state_dict(
            self,
            state_dict: dict[str, torch.Tensor],
            prefix: str,
            local_metadata: dict[str, Any],
            strict: bool,
            missing_keys: list[str],
            unexpected_keys: list[str],
            error_msgs: list[str],
        ) -> None:
        merged_key = prefix + "WQKV.W"
        q_key = prefix + "WQ.W"
        k_key = prefix + "WK.W"
        v_key = prefix + "WV.W"
        if merged_key not in state_dict and q_key in state_dict and k_key in state_dict and v_key in state_dict:
            state_dict[merged_key] = torch.cat(
                [state_dict.pop(q_key), state_dict.pop(k_key), state_dict.pop(v_key)],
                dim=0,
            )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )


class TransformerBlock(nn.Module):
    def __init__(
            self, 
            d_model: int, 
            num_heads: int,
            d_ff: int,
            max_seq_len: int | None = None,
            theta: float | None = None,
            device: torch.device | None = None, 
            dtype: torch.dtype | None = None,
            num_kv_heads: int | None = None,
            use_qk_norm: bool = True,
            qk_norm_eps: float = 1e-6,
            attn_logit_softcap: float | None = None,
            rope_scaling_type: str | None = None,
            rope_scaling_factor: float = 1.0,
            rope_base_context_length: int | None = None,
            attention_window_size: int | None = None,
            attention_global_tokens: int = 0,
            num_experts: int | None = None,
            num_experts_per_token: int = 2,
            num_shared_experts: int = 0,
            moe_capacity_factor: float | None = None,
            moe_capacity_factor_eval: float | None = None,
            moe_min_capacity: int = 4,
            moe_jitter_eps: float = 0.0,
            moe_aux_loss_coef: float = 0.0,
            moe_z_loss_coef: float = 0.0,
            moe_router_fp32: bool = True,
            moe_router_balance_strategy: str = "aux_loss",
            moe_router_bias_update_rate: float = 0.01,
            zero_init_residual: bool = True,
        ):
        super().__init__()
        self.rms1 = RMSNorm(d_model=d_model, device=device, dtype=dtype)
        self.mha = MultiHeadSelfAttention(
            d_model=d_model, 
            num_heads=num_heads, 
            use_rope=theta is not None,
            max_seq_len=max_seq_len, 
            theta=theta, 
            device=device, 
            dtype=dtype,
            num_kv_heads=num_kv_heads,
            use_qk_norm=use_qk_norm,
            qk_norm_eps=qk_norm_eps,
            logit_softcap=attn_logit_softcap,
            rope_scaling_type=rope_scaling_type,
            rope_scaling_factor=rope_scaling_factor,
            rope_base_context_length=rope_base_context_length,
            attention_window_size=attention_window_size,
            attention_global_tokens=attention_global_tokens,
            zero_init_output=zero_init_residual,
        )
        self.rms2 = RMSNorm(d_model=d_model, device=device, dtype=dtype)
        if num_experts is not None and num_experts > 1:
            self.ff = MoESwiGLU(
                d_model=d_model,
                d_ff=d_ff,
                num_experts=num_experts,
                num_experts_per_token=num_experts_per_token,
                num_shared_experts=num_shared_experts,
                device=device,
                dtype=dtype,
                capacity_factor=moe_capacity_factor,
                capacity_factor_eval=moe_capacity_factor_eval,
                min_capacity=moe_min_capacity,
                jitter_eps=moe_jitter_eps,
                aux_loss_coef=moe_aux_loss_coef,
                z_loss_coef=moe_z_loss_coef,
                router_fp32=moe_router_fp32,
                balance_strategy=moe_router_balance_strategy,
                bias_update_rate=moe_router_bias_update_rate,
                zero_init_output=zero_init_residual,
            )
        else:
            self.ff = SwiGLU(
                d_model=d_model,
                d_ff=d_ff,
                device=device,
                dtype=dtype,
                zero_init_output=zero_init_residual,
            )
        self.last_moe_stats = None

    def forward(
            self, 
            x: torch.Tensor, # (B, seq_len, d_model),
            token_positions: torch.Tensor | None = None,
            document_ids: torch.Tensor | None = None,
            kv_cache: KVCache | None = None,
            use_cache: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, KVCache]:
        attn_output = self.mha(
            self.rms1(x),
            token_positions=token_positions,
            document_ids=document_ids,
            kv_cache=kv_cache,
            use_cache=use_cache,
        )
        if use_cache:
            attn_output, updated_cache = attn_output
        else:
            updated_cache = kv_cache
        x = x + attn_output # (B, seq_len, d_model),
        ff_output = self.ff(self.rms2(x))
        self.last_moe_stats = getattr(self.ff, "last_routing_stats", None)
        x = x + ff_output # (B, seq_len, d_model),
        if use_cache:
            return x, updated_cache
        return x
    

class TransformerLM(nn.Module):
    def __init__(
            self, 
            vocab_size: int,
            context_length: int,
            d_model: int, 
            num_layers: int,
            num_heads: int,
            d_ff: int,
            rope_theta: float | None = None,
            device: torch.device | None = None, 
            dtype: torch.dtype | None = None,
            num_kv_heads: int | None = None,
            scale_embeddings: bool = True,
            embedding_init_std: float | None = None,
            use_qk_norm: bool = True,
            qk_norm_eps: float = 1e-6,
            attn_logit_softcap: float | None = None,
            final_logit_softcap: float | None = None,
            rope_scaling_type: str | None = None,
            rope_scaling_factor: float = 1.0,
            rope_base_context_length: int | None = None,
            attention_window_size: int | None = None,
            attention_global_tokens: int = 0,
            num_experts: int | None = None,
            num_experts_per_token: int = 2,
            moe_layers: list[int] | tuple[int, ...] | None = None,
            tie_embeddings: bool = False,
            zero_init_residual: bool = True,
            max_mtp_tokens: int = 1,
            num_shared_experts: int = 0,
            moe_capacity_factor: float | None = None,
            moe_capacity_factor_eval: float | None = None,
            moe_min_capacity: int = 4,
            moe_jitter_eps: float = 0.0,
            moe_aux_loss_coef: float = 0.0,
            moe_z_loss_coef: float = 0.0,
            moe_router_fp32: bool = True,
            moe_router_balance_strategy: str = "aux_loss",
            moe_router_bias_update_rate: float = 0.01,
        ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.head_dim = d_model // num_heads
        self.d_ff = d_ff
        self.context_length = context_length
        self.rope_theta = rope_theta
        self.scale_embeddings = scale_embeddings
        self.embedding_init_std = embedding_init_std
        self.use_qk_norm = use_qk_norm
        self.qk_norm_eps = qk_norm_eps
        self.attn_logit_softcap = attn_logit_softcap
        self.final_logit_softcap = final_logit_softcap
        self.rope_scaling_type = rope_scaling_type
        self.rope_scaling_factor = rope_scaling_factor
        self.rope_base_context_length = rope_base_context_length
        self.attention_window_size = attention_window_size
        self.attention_global_tokens = attention_global_tokens
        self.num_experts = num_experts
        self.num_experts_per_token = num_experts_per_token
        self.tie_embeddings = tie_embeddings
        self.zero_init_residual = zero_init_residual
        if max_mtp_tokens <= 0:
            raise ValueError(f"max_mtp_tokens must be positive, got {max_mtp_tokens}.")
        self.max_mtp_tokens = max_mtp_tokens
        self.num_shared_experts = num_shared_experts
        self.moe_capacity_factor = moe_capacity_factor
        self.moe_capacity_factor_eval = moe_capacity_factor_eval
        self.moe_min_capacity = moe_min_capacity
        self.moe_jitter_eps = moe_jitter_eps
        self.moe_aux_loss_coef = moe_aux_loss_coef
        self.moe_z_loss_coef = moe_z_loss_coef
        self.moe_router_fp32 = moe_router_fp32
        self.moe_router_balance_strategy = moe_router_balance_strategy
        self.moe_router_bias_update_rate = moe_router_bias_update_rate

        if moe_layers is not None and (num_experts is None or num_experts <= 1):
            raise ValueError("num_experts must be greater than 1 when moe_layers is provided.")
        if moe_layers is None:
            moe_layer_set = set(range(num_layers)) if num_experts is not None and num_experts > 1 else set()
        else:
            moe_layer_set = set(moe_layers)
            invalid_layers = sorted(layer for layer in moe_layer_set if layer < 0 or layer >= num_layers)
            if invalid_layers:
                raise ValueError(f"Invalid moe_layers {invalid_layers}; valid layer indices are in [0, {num_layers - 1}].")
        self.moe_layers = tuple(sorted(moe_layer_set))

        self.embedding = Embedding(
            num_embeddings=vocab_size, 
            embedding_dim=d_model, 
            device=device, 
            dtype=dtype,
            scale_by_sqrt=scale_embeddings,
            init_std=embedding_init_std,
        )
        self.transformer = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    max_seq_len=context_length,
                    theta=rope_theta,
                    device=device,
                    dtype=dtype,
                    num_kv_heads=self.num_kv_heads,
                    use_qk_norm=use_qk_norm,
                    qk_norm_eps=qk_norm_eps,
                    attn_logit_softcap=attn_logit_softcap,
                    rope_scaling_type=rope_scaling_type,
                    rope_scaling_factor=rope_scaling_factor,
                    rope_base_context_length=rope_base_context_length,
                    attention_window_size=attention_window_size,
                    attention_global_tokens=attention_global_tokens,
                    num_experts=num_experts if i in moe_layer_set else None,
                    num_experts_per_token=num_experts_per_token,
                    zero_init_residual=zero_init_residual,
                    num_shared_experts=num_shared_experts,
                    moe_capacity_factor=moe_capacity_factor,
                    moe_capacity_factor_eval=moe_capacity_factor_eval,
                    moe_min_capacity=moe_min_capacity,
                    moe_jitter_eps=moe_jitter_eps,
                    moe_aux_loss_coef=moe_aux_loss_coef,
                    moe_z_loss_coef=moe_z_loss_coef,
                    moe_router_fp32=moe_router_fp32,
                    moe_router_balance_strategy=moe_router_balance_strategy,
                    moe_router_bias_update_rate=moe_router_bias_update_rate,
                )
                for i in range(num_layers)
            ]
        )
        final_norm = RMSNorm(d_model=d_model, device=device, dtype=dtype)
        lm_head = Linear(in_features=d_model, out_features=vocab_size, device=device, dtype=dtype)
        self.output = nn.Sequential(final_norm, lm_head)
        if self.tie_embeddings:
            self.output[1].W = self.embedding.W
        self.mtp_heads = nn.ModuleList(
            [Linear(in_features=d_model, out_features=vocab_size, device=device, dtype=dtype) for _ in range(max_mtp_tokens - 1)]
        )
        self.last_moe_metrics = self._empty_moe_metrics(self.embedding.W.device)

    def forward(
            self, 
            in_indices: torch.Tensor, # (B, seq_len),
            document_ids: torch.Tensor | None = None,
            kv_caches: list[KVCache | None] | None = None,
            use_cache: bool = False,
            return_hidden: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, list[KVCache]]:
        hidden_output = self._forward_hidden(
            in_indices,
            document_ids=document_ids,
            kv_caches=kv_caches,
            use_cache=use_cache,
        )
        if use_cache:
            hidden_states, updated_caches = hidden_output
        else:
            hidden_states = hidden_output
            updated_caches = None
        if return_hidden:
            if use_cache:
                return hidden_states, updated_caches
            return hidden_states
        logits = self.compute_logits(hidden_states)
        if use_cache:
            return logits, updated_caches
        return logits

    def _forward_hidden(
            self,
            in_indices: torch.Tensor,
            document_ids: torch.Tensor | None = None,
            kv_caches: list[KVCache | None] | None = None,
            use_cache: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, list[KVCache]]:
        if in_indices.ndim != 2:
            raise ValueError(f"in_indices must have shape (batch, seq_len), got {tuple(in_indices.shape)}")
        if in_indices.size(1) > self.context_length:
            raise ValueError(
                f"Input sequence length {in_indices.size(1)} exceeds context length {self.context_length}."
            )
        if kv_caches is not None and len(kv_caches) != self.num_layers:
            raise ValueError(f"Expected {self.num_layers} KV caches, got {len(kv_caches)}.")

        if kv_caches is None:
            kv_caches = [None] * self.num_layers
        if document_ids is not None:
            if document_ids.shape != in_indices.shape:
                raise ValueError(
                    f"document_ids must match in_indices shape, got {tuple(document_ids.shape)} "
                    f"and {tuple(in_indices.shape)}."
                )
            if use_cache and any(cache is not None and not cache.is_empty() for cache in kv_caches):
                raise ValueError("document_ids are only supported for full-sequence forward passes, not cached decoding.")

        non_empty_caches = [cache for cache in kv_caches if cache is not None and not cache.is_empty()]
        past_seq_len = non_empty_caches[0].get_seq_len() if non_empty_caches else 0
        for layer_idx, cache in enumerate(kv_caches):
            if cache is None or cache.is_empty():
                continue
            if cache.get_seq_len() != past_seq_len:
                raise ValueError(
                    f"KV cache at layer {layer_idx} has sequence length {cache.get_seq_len()}, expected {past_seq_len}."
                )
            if cache.keys is not None and cache.keys.size(0) != in_indices.size(0):
                raise ValueError(
                    f"KV cache at layer {layer_idx} has batch size {cache.keys.size(0)}, expected {in_indices.size(0)}."
                )
            if cache.values is not None and cache.values.size(0) != in_indices.size(0):
                raise ValueError(
                    f"KV cache at layer {layer_idx} has batch size {cache.values.size(0)}, expected {in_indices.size(0)}."
                )
        if past_seq_len + in_indices.size(1) > self.context_length:
            raise ValueError(
                f"Cached length {past_seq_len} plus input length {in_indices.size(1)} exceeds context length {self.context_length}."
            )

        token_positions = torch.arange(
            past_seq_len,
            past_seq_len + in_indices.size(1),
            device=in_indices.device,
        )
        x = self.embedding(in_indices) # (B, seq_len, d_model),
        updated_caches: list[KVCache] = []
        moe_aux_loss = x.new_zeros((), dtype=torch.float32)
        moe_z_loss = x.new_zeros((), dtype=torch.float32)
        moe_dropped_tokens = 0
        moe_tokens_dispatched = 0
        expert_loads: list[torch.Tensor] = []
        expert_importances: list[torch.Tensor] = []
        capacities: list[int | None] = []
        for i in range(self.num_layers):
            block_output = self.transformer[i](
                x,
                token_positions=token_positions,
                document_ids=document_ids,
                kv_cache=kv_caches[i],
                use_cache=use_cache,
            )
            if use_cache:
                x, updated_cache = block_output
                updated_caches.append(updated_cache)
            else:
                x = block_output
            block_stats = getattr(self.transformer[i], "last_moe_stats", None)
            if block_stats is not None:
                moe_aux_loss = moe_aux_loss + block_stats.aux_loss.to(torch.float32)
                moe_z_loss = moe_z_loss + block_stats.z_loss.to(torch.float32)
                moe_dropped_tokens += block_stats.dropped_tokens
                moe_tokens_dispatched += block_stats.tokens_dispatched
                expert_loads.append(block_stats.expert_load.detach())
                expert_importances.append(block_stats.expert_importance.detach())
                capacities.append(block_stats.capacity)
        x = self.output[0](x) # (B, seq_len, d_model)
        self.last_moe_metrics = {
            "aux_loss": moe_aux_loss,
            "z_loss": moe_z_loss,
            "dropped_tokens": moe_dropped_tokens,
            "tokens_dispatched": moe_tokens_dispatched,
            "expert_loads": expert_loads,
            "expert_importances": expert_importances,
            "capacities": capacities,
        }
        if use_cache:
            return x, updated_caches
        return x

    def compute_logits(self, hidden_states: torch.Tensor, *, mtp_offset: int = 1) -> torch.Tensor:
        if mtp_offset <= 0:
            raise ValueError(f"mtp_offset must be positive, got {mtp_offset}.")
        if mtp_offset > self.max_mtp_tokens:
            raise ValueError(
                f"mtp_offset {mtp_offset} exceeds configured max_mtp_tokens={self.max_mtp_tokens}."
            )
        if mtp_offset == 1:
            logits = self.output[1](hidden_states)
        else:
            logits = self.mtp_heads[mtp_offset - 2](hidden_states)
        return apply_logit_softcap(logits, self.final_logit_softcap)

    def compute_mtp_logits(
            self,
            hidden_states: torch.Tensor,
            *,
            num_targets: int | None = None,
        ) -> list[torch.Tensor]:
        target_horizon = self.max_mtp_tokens if num_targets is None else num_targets
        if target_horizon <= 0:
            raise ValueError(f"num_targets must be positive, got {target_horizon}.")
        if target_horizon > self.max_mtp_tokens:
            raise ValueError(
                f"num_targets {target_horizon} exceeds configured max_mtp_tokens={self.max_mtp_tokens}."
            )
        return [self.compute_logits(hidden_states, mtp_offset=offset) for offset in range(1, target_horizon + 1)]

    def set_attention_window_size(self, attention_window_size: int | None) -> None:
        if attention_window_size is not None and attention_window_size <= 0:
            raise ValueError(
                f"attention_window_size must be positive when provided, got {attention_window_size}."
            )
        self.attention_window_size = attention_window_size
        for block in self.transformer:
            block.mha.set_attention_window_size(attention_window_size)

    def get_config(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "context_length": self.context_length,
            "d_model": self.d_model,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "num_kv_heads": self.num_kv_heads,
            "d_ff": self.d_ff,
            "rope_theta": self.rope_theta,
            "scale_embeddings": self.scale_embeddings,
            "embedding_init_std": self.embedding_init_std,
            "use_qk_norm": self.use_qk_norm,
            "qk_norm_eps": self.qk_norm_eps,
            "attn_logit_softcap": self.attn_logit_softcap,
            "final_logit_softcap": self.final_logit_softcap,
            "rope_scaling_type": self.rope_scaling_type,
            "rope_scaling_factor": self.rope_scaling_factor,
            "rope_base_context_length": self.rope_base_context_length,
            "attention_window_size": self.attention_window_size,
            "attention_global_tokens": self.attention_global_tokens,
            "num_experts": self.num_experts,
            "num_experts_per_token": self.num_experts_per_token,
            "moe_layers": list(self.moe_layers) if self.num_experts is not None and self.num_experts > 1 else None,
            "tie_embeddings": self.tie_embeddings,
            "zero_init_residual": self.zero_init_residual,
            "max_mtp_tokens": self.max_mtp_tokens,
            "num_shared_experts": self.num_shared_experts,
            "moe_capacity_factor": self.moe_capacity_factor,
            "moe_capacity_factor_eval": self.moe_capacity_factor_eval,
            "moe_min_capacity": self.moe_min_capacity,
            "moe_jitter_eps": self.moe_jitter_eps,
            "moe_aux_loss_coef": self.moe_aux_loss_coef,
            "moe_z_loss_coef": self.moe_z_loss_coef,
            "moe_router_fp32": self.moe_router_fp32,
            "moe_router_balance_strategy": self.moe_router_balance_strategy,
            "moe_router_bias_update_rate": self.moe_router_bias_update_rate,
        }

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> TransformerLM:
        resolved_config = dict(config)
        # Preserve legacy checkpoint/run-dir behavior for configs saved before QK-Norm existed.
        resolved_config.setdefault("use_qk_norm", False)
        resolved_config.setdefault("max_mtp_tokens", 1)
        return cls(**resolved_config)

    def _empty_moe_metrics(self, device: torch.device) -> dict[str, Any]:
        zero = torch.zeros((), dtype=torch.float32, device=device)
        return {
            "aux_loss": zero,
            "z_loss": zero,
            "dropped_tokens": 0,
            "tokens_dispatched": 0,
            "expert_loads": [],
            "expert_importances": [],
            "capacities": [],
        }

    def generate(
            self,
            input_ids: torch.Tensor,
            *,
            max_new_tokens: int,
            temperature: float = 1.0,
            strategy: str = "greedy",
            top_k: int | None = None,
            top_p: float | None = None,
            bos_token_id: int | None = None,
            eos_token_id: int | None = None,
            use_kv_cache: bool = True,
        ) -> torch.Tensor:
        from .inference.decoding import generate

        return generate(
            self,
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            strategy=strategy,
            top_k=top_k,
            top_p=top_p,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            use_kv_cache=use_kv_cache,
        )
    

class CrossEntropyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        
    def forward(
            self, 
            inputs: torch.Tensor, # (B1, B2, ..., Bn, C)
            targets: torch.Tensor, # (B1, B2, ..., Bn) 
        ) -> torch.Tensor:
        target_logits = torch.gather(inputs, dim=-1, index=targets.unsqueeze(-1)) # (B1, B2, ..., Bn, 1) 
        target_logits = target_logits.squeeze() # (B1, B2, ..., Bn) 
        inputs_max = torch.max(inputs, dim=-1, keepdim=True).values # (B1, B2, ..., Bn, 1) 
        inputs_normalized = inputs - inputs_max # (B1, B2, ..., Bn, C) 
        target_logits_normalized = target_logits - inputs_max.squeeze() # (B1, B2, ..., Bn) 
        inputs_normalized_exp_sum = torch.sum(torch.exp(inputs_normalized), dim=-1) # (B1, B2, ..., Bn) 
        loss_values = - target_logits_normalized + torch.log(inputs_normalized_exp_sum) # (B1, B2, ..., Bn) 
        loss = loss_values.mean() # (1,)
        return loss
    
