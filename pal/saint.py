import math
import torch
import torch.nn as nn
from typing import Optional


class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        y, _ = self.attn(x, x, x, attn_mask=attn_mask)
        x = self.norm1(x + self.dropout(y))
        y = self.ffn(x)
        x = self.norm2(x + self.dropout(y))
        return x


class TransformerDecoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, self_mask: Optional[torch.Tensor] = None, cross_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        y, _ = self.self_attn(x, x, x, attn_mask=self_mask)
        x = self.norm1(x + self.dropout(y))
        y, _ = self.cross_attn(x, memory, memory, attn_mask=cross_mask)
        x = self.norm2(x + self.dropout(y))
        y = self.ffn(x)
        x = self.norm3(x + self.dropout(y))
        return x


class SAINT(nn.Module):
    """SAINT-style encoder-decoder for Knowledge Tracing.

    Encoder consumes question tokens (item + difficulty + text + time).
    Decoder consumes response tokens (prev correctness [+ time]) and cross-attends to encoder.
    Outputs per-time-step correctness logits.
    """

    def __init__(self,
                 num_items: int,
                 d_model: int = 128,
                 num_heads: int = 4,
                 num_layers: int = 2,
                 dropout: float = 0.2,
                 text_input_dim: int = 384,
                 max_time_bin: int = 100) -> None:
        super().__init__()
        self.num_items = num_items
        self.d_model = d_model

        # Shared embeddings
        self.item_embed = nn.Embedding(num_items + 1, d_model)
        self.diff_embed = nn.Embedding(3, d_model)
        self.ans_embed = nn.Embedding(2, d_model)
        self.text_proj = nn.Linear(text_input_dim, d_model)
        self.time_embed = nn.Embedding(max_time_bin + 1, d_model)
        # Absolute positional embedding for order signal (shared enc/dec)
        self.pos_embed = nn.Embedding(2048, d_model)
        self.emb_scale = math.sqrt(d_model)
        self.emb_dropout = nn.Dropout(dropout)

        # Stacks
        self.enc_layers = nn.ModuleList([TransformerEncoderBlock(d_model, num_heads, dropout) for _ in range(num_layers)])
        self.dec_layers = nn.ModuleList([TransformerDecoderBlock(d_model, num_heads, dropout) for _ in range(num_layers)])

        self.out = nn.Linear(d_model, 1)

    def forward(self,
                item_ids: torch.Tensor,
                difficulties: torch.Tensor,
                correctness: torch.Tensor,
                time_gaps: torch.Tensor,
                text_embeds: torch.Tensor,
                return_logits: bool = False) -> torch.Tensor:
        B, T = item_ids.shape

        # Encoder tokens: question features at each t
        q_item = self.item_embed(item_ids)
        q_diff = self.diff_embed(difficulties)
        q_text = self.text_proj(text_embeds)
        time_bins = torch.clamp(time_gaps.long(), min=0, max=self.time_embed.num_embeddings - 1)
        q_time = self.time_embed(time_bins)
        pos_ids = torch.arange(T, device=item_ids.device).unsqueeze(0).expand(B, T)
        q_pos = self.pos_embed(pos_ids)
        q_tok = q_item + q_diff + q_text + q_time
        q_x = q_tok * self.emb_scale + q_pos
        q_x = self.emb_dropout(q_x)

        # Decoder tokens: previous responses at each t
        prev_corr = torch.zeros_like(correctness)
        prev_corr[:, 1:] = correctness[:, :-1]
        r_ans = self.ans_embed(prev_corr.long().clamp(min=0, max=1))
        # Use shifted time for decoder stream (prev_time like SAKT)
        prev_time = torch.zeros_like(time_gaps)
        prev_time[:, 1:] = time_gaps[:, :-1]
        prev_time_bins = torch.clamp(prev_time.long(), min=0, max=self.time_embed.num_embeddings - 1)
        r_time = self.time_embed(prev_time_bins)
        r_pos = q_pos  # same absolute positions
        r_tok = r_ans + r_time
        r_x = r_tok * self.emb_scale + r_pos
        r_x = self.emb_dropout(r_x)

        # Masks
        causal_mask = torch.triu(torch.ones((T, T), device=item_ids.device), diagonal=1).bool()

        # Encode
        mem = q_x
        for layer in self.enc_layers:
            mem = layer(mem, attn_mask=None)

        # Decode with masked self-attn and cross-attn to mem
        y = r_x
        for layer in self.dec_layers:
            y = layer(y, mem, self_mask=causal_mask, cross_mask=None)

        logits = self.out(y).squeeze(-1)
        if return_logits:
            return logits
        return torch.sigmoid(logits)


