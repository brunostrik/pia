"""
Lusitano-700M — referência de arquitetura (PyTorch).

Transformer decoder-only otimizado para inferência em CPU:
  * Grouped-Query Attention (GQA)  -> KV-cache 4x menor
  * Attention híbrida SWA/global   -> O(n*w) nas camadas locais
  * SwiGLU FFN, RMSNorm pre-norm + QK-Norm, RoPE, tied embeddings

Este arquivo é um esqueleto didático/funcional; para produção use
llama.cpp (GGUF) na inferência e este módulo apenas no treinamento.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# Configuração
# --------------------------------------------------------------------------
@dataclass
class LusitanoConfig:
    vocab_size: int = 32_000
    d_model: int = 1_536
    n_layers: int = 24
    n_heads: int = 12            # head_dim = 128
    n_kv_heads: int = 3          # GQA 4:1
    intermediate: int = 4_096    # SwiGLU (~2,7x d_model; alvo ~644M params)
    max_seq_len: int = 4_096
    swa_window: int = 512        # janela das camadas locais
    local_ratio: int = 2         # 1 a cada `local_ratio` camadas é global
    rope_base: float = 10_000.0
    rms_norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_embeddings: bool = True

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads


# --------------------------------------------------------------------------
# Blocos
# --------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """Normalização RMS (sem média central) — mais barata que LayerNorm."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def build_rope_cache(seq_len: int, head_dim: int, base: float,
                     device=None, dtype=torch.float32):
    """Pré-computa cosseno/seno de RoPE (cache reutilizável na inferência)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2,
                                           device=device, dtype=dtype) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=dtype)
    freqs = torch.outer(t, inv_freq)                 # [seq, hd/2]
    emb = torch.cat((freqs, freqs), dim=-1)          # [seq, hd]
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor,
               cos: torch.Tensor, sin: torch.Tensor):
    """q,k: [B, H, T, D]; cos/sin: [T, D] broadcast."""
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_out = q * cos + _rotate_half(q) * sin
    k_out = k * cos + _rotate_half(k) * sin
    return q_out, k_out


class HybridAttention(nn.Module):
    """Attention com GQA + QK-Norm + máscara deslizante opcional (SWA)."""

    def __init__(self, cfg: LusitanoConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        # camada par => local (sliding window); ímpar => global
        self.is_local = (layer_idx % cfg.local_ratio == 0)

        hd = cfg.head_dim
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads     # grupos GQA

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * hd, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.n_kv_heads * hd, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.n_kv_heads * hd, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * hd, cfg.d_model, bias=False)

        # QK-Norm: estabilidade com LR agressiva em modelos pequenos
        self.q_norm = RMSNorm(hd, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(hd, cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor,
                cos: torch.Tensor, sin: torch.Tensor,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, _ = x.shape
        hd = self.cfg.head_dim

        q = self.q_proj(x).view(B, T, self.n_heads, hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, hd).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = apply_rope(q, k, cos, sin)

        # GQA: expandir KV sem copiar pesos (repeat_interleave barato aqui)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=self.cfg.dropout if self.training else 0.0,
            is_causal=(mask is None),  # SDPA causal nativo quando sem máscara extra
        )
        out = out.transpose(1, 2).reshape(B, T, self.cfg.d_model)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    """FFN com ativação GLU-SiLU (3 matrizes, sem viés)."""

    def __init__(self, cfg: LusitanoConfig):
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.intermediate, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.intermediate, bias=False)
        self.down = nn.Linear(cfg.intermediate, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: LusitanoConfig, layer_idx: int):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.attn = HybridAttention(cfg, layer_idx)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin, mask):
        x = x + self.attn(self.attn_norm(x), cos, sin, mask)
        x = x + self.ffn(self.ffn_norm(x))
        return x


# --------------------------------------------------------------------------
# Máscaras (SWA)
# --------------------------------------------------------------------------
def make_swa_mask(T: int, window: int, kv_offset: int = 0,
                  device=None) -> torch.Tensor:
    """Máscara aditiva: permite atenção causal + dentro da janela deslizante."""
    rows = torch.arange(T, device=device).unsqueeze(1) + kv_offset
    cols = torch.arange(T + kv_offset, device=device).unsqueeze(0)
    causal = cols > rows
    too_far = cols < (rows - window + 1)
    return torch.where(causal | too_far,
                       torch.tensor(float("-inf"), device=device),
                       torch.tensor(0.0, device=device))


# --------------------------------------------------------------------------
# Modelo completo
# --------------------------------------------------------------------------
class LusitanoForCausalLM(nn.Module):
    def __init__(self, cfg: LusitanoConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(
            TransformerBlock(cfg, i) for i in range(cfg.n_layers))
        self.final_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        self._rope_cache: tuple[torch.Tensor, torch.Tensor] | None = None

        self.apply(self._init)

    def _init(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def get_rope(self, T: int, device):
        if self._rope_cache is None or self._rope_cache[0].shape[0] < T \
                or self._rope_cache[0].device != device:
            self._rope_cache = build_rope_cache(
                max(T, self.cfg.max_seq_len), self.cfg.head_dim,
                self.cfg.rope_base, device=device)
        cos, sin = self._rope_cache
        return cos[:T], sin[:T]

    def forward(self, input_ids: torch.Tensor,
                labels: torch.Tensor | None = None) -> dict:
        B, T = input_ids.shape
        x = self.embed(input_ids)
        cos, sin = self.get_rope(T, x.device)

        global_mask = None                      # causal implícito no SDPA
        local_mask = make_swa_mask(T, self.cfg.swa_window, device=x.device)

        for layer in self.layers:
            mask = local_mask if layer.attn.is_local else global_mask
            x = layer(x, cos, sin, mask)

        logits = self.lm_head(self.final_norm(x))
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.cfg.vocab_size),
                shift_labels.view(-1), ignore_index=-100)
        return {"logits": logits, "loss": loss}

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 256,
                 temperature: float = 0.7, top_p: float = 0.9,
                 eos_id: int | None = None) -> torch.Tensor:
        """Geração simples (sem KV-cache) — suficiente p/ smoke test."""
        self.eval()
        for _ in range(max_new_tokens):
            ids = input_ids[:, -self.cfg.max_seq_len:]
            logits = self.forward(ids)["logits"][:, -1, :] / max(temperature, 1e-5)
            if top_p < 1.0:
                srt, idx = torch.sort(logits, descending=True)
                cum = torch.cumsum(F.softmax(srt, -1), -1)
                cut = cum > top_p
                cut[..., 1:] = cut[..., :-1].clone()
                cut[..., 0] = False
                logits = logits.scatter(-1, idx.masked_fill(~cut, 0), float("-inf"))
            nxt = torch.multinomial(F.softmax(logits, -1), num_samples=1)
            input_ids = torch.cat([input_ids, nxt], dim=1)
            if eos_id is not None and int(nxt) == eos_id:
                break
        return input_ids

    def num_parameters(self) -> int:
        cfg = self.cfg
        emb = cfg.vocab_size * cfg.d_model
        per_layer_attn = (cfg.d_model * cfg.n_heads * cfg.head_dim      # q
                          + 2 * cfg.d_model * cfg.n_kv_heads * cfg.head_dim  # k,v
                          + cfg.n_heads * cfg.head_dim * cfg.d_model)   # o
        per_layer_ffn = 3 * cfg.d_model * cfg.intermediate
        total = emb + cfg.n_layers * (per_layer_attn + per_layer_ffn)
        if not cfg.tie_embeddings:
            total += emb
        return total


if __name__ == "__main__":
    # Contagem analítica do modelo alvo (não instancia para economizar RAM)
    full_cfg = LusitanoConfig()
    m = LusitanoForCausalLM.__new__(LusitanoForCausalLM)
    m.cfg = full_cfg
    print(f"Parâmetros Lusitano-700M (analítico): {m.num_parameters()/1e6:.1f} M")

    # Smoke test com versão mini da MESMA arquitetura
    cfg = LusitanoConfig(d_model=192, n_layers=4, n_heads=6, n_kv_heads=2,
                         intermediate=384, max_seq_len=256, swa_window=64,
                         vocab_size=5000)
    model = LusitanoForCausalLM(cfg)
    print(f"Mini instanciado: {sum(p.numel() for p in model.parameters())/1e6:.2f} M")
    x = torch.randint(0, cfg.vocab_size, (2, 128))
    y = model(x, labels=x)
    print("forward+loss ok:", float(y["loss"]))
    gen = model.generate(x[:1, :8], max_new_tokens=16)
    print("generate ok ->", tuple(gen.shape))
