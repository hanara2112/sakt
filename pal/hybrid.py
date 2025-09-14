from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SAKTHLRHybrid(nn.Module):
    """SAKT-style encoder with optional HLR fusion (feature-level or logit-level).

    Inputs mirror SAKT, with an additional optional hlr_probs tensor (B, T).
    If fuse='feature', hlr_probs are projected to d_model and added to token embeddings.
    If fuse='logit', final logits are a learned convex combination of SAKT logits and HLR logits.
    """

    def __init__(self,
                 num_items: int,
                 d_model: int = 128,
                 num_heads: int = 4,
                 dropout: float = 0.2,
                 text_input_dim: int = 384,
                 max_time_bin: int = 100,
                 fuse: str = 'logit') -> None:
        super().__init__()
        assert fuse in ('feature', 'logit')
        self.num_items = num_items
        self.d_model = d_model
        self.fuse = fuse

        self.item_embed = nn.Embedding(num_items + 1, d_model)
        self.diff_embed = nn.Embedding(3, d_model)
        self.ans_embed = nn.Embedding(2, d_model)
        self.text_proj = nn.Linear(text_input_dim, d_model)
        self.time_embed = nn.Embedding(max_time_bin + 1, d_model)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)

        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Heads
        self.out = nn.Linear(d_model, 1)
        if self.fuse == 'feature':
            self.hlr_proj = nn.Linear(1, d_model)
        else:
            # logit fusion gate
            self.gate = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, 1),
            )

    def forward(self,
                item_ids: torch.Tensor,
                difficulties: torch.Tensor,
                correctness: torch.Tensor,
                time_gaps: torch.Tensor,
                text_embeds: torch.Tensor,
                hlr_probs: Optional[torch.Tensor] = None,
                return_logits: bool = False) -> torch.Tensor:
        B, T = item_ids.shape

        prev_corr = torch.zeros_like(correctness)
        prev_corr[:, 1:] = correctness[:, :-1]
        prev_time = torch.zeros_like(time_gaps)
        prev_time[:, 1:] = time_gaps[:, :-1]

        x_item = self.item_embed(item_ids)
        x_diff = self.diff_embed(difficulties)
        x_ans = self.ans_embed(prev_corr.long().clamp(min=0, max=1))
        x_text = self.text_proj(text_embeds)
        time_bins = torch.clamp(prev_time.long(), min=0, max=self.time_embed.num_embeddings - 1)
        x_time = self.time_embed(time_bins)

        x = x_item + x_diff + x_ans + x_text + x_time

        if self.fuse == 'feature':
            assert hlr_probs is not None, 'hlr_probs required for feature fusion'
            x = x + self.hlr_proj(hlr_probs.unsqueeze(-1))

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        attn_mask = torch.triu(torch.ones((T, T), device=x.device), diagonal=1).bool()
        y, _ = self.attn(q, k, v, attn_mask=attn_mask)
        x = self.norm1(x + self.dropout(y))
        x = self.norm2(x + self.dropout(self.ffn(x)))

        sakt_logits = self.out(x).squeeze(-1)

        if self.fuse == 'logit':
            assert hlr_probs is not None, 'hlr_probs required for logit fusion'
            # convert HLR probs to logits safely
            eps = 1e-6
            hlr_clamped = hlr_probs.clamp(min=eps, max=1.0 - eps)
            hlr_logits = torch.log(hlr_clamped / (1.0 - hlr_clamped))
            alpha = torch.sigmoid(self.gate(x)).squeeze(-1)
            logits = alpha * sakt_logits + (1.0 - alpha) * hlr_logits
        else:
            logits = sakt_logits

        if return_logits:
            return logits
        return torch.sigmoid(logits)


