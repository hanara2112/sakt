from typing import Dict, Optional
import os

import torch

from pal.sakt import SAKT
from pal.hybrid import SAKTHLRHybrid
from pal.hlr import HLRModel


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class SAKTPredictor:
    def __init__(self, num_items: int, checkpoint_path: str, d_model: int = 96) -> None:
        self.model = SAKT(num_items=num_items, d_model=d_model, num_heads=4, dropout=0.3, text_input_dim=384).to(DEVICE)
        state = torch.load(checkpoint_path, map_location=DEVICE)
        self.model.load_state_dict(state)
        self.model.eval()
        self.temp: float = 1.0

    def set_temperature(self, T: float) -> None:
        self.temp = max(1e-4, float(T))

    @torch.no_grad()
    def predict_probs(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        for k in batch:
            if isinstance(batch[k], torch.Tensor):
                batch[k] = batch[k].to(DEVICE)
        logits = self.model(batch['item_ids'], batch['difficulties'], batch['correctness'], batch['time_gaps'], batch['text_embeds'], return_logits=True)
        return torch.sigmoid(logits / self.temp)


class HybridPredictor:
    def __init__(self, num_items: int, checkpoint_path: str, d_model: int = 96, fuse: str = 'logit') -> None:
        self.model = SAKTHLRHybrid(num_items=num_items, d_model=d_model, num_heads=4, dropout=0.3, text_input_dim=384, fuse=fuse).to(DEVICE)
        state = torch.load(checkpoint_path, map_location=DEVICE)
        self.model.load_state_dict(state)
        self.model.eval()
        self.temp: float = 1.0
        self.hlr = HLRModel()
        self.difficulty_map = {0: 'easy', 1: 'medium', 2: 'hard'}

    def set_temperature(self, T: float) -> None:
        self.temp = max(1e-4, float(T))

    @torch.no_grad()
    def predict_probs(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        from pal.train_sakt import compute_hlr_probs_for_batch  # reuse util
        for k in batch:
            if isinstance(batch[k], torch.Tensor):
                batch[k] = batch[k].to(DEVICE)
        hlr_probs = compute_hlr_probs_for_batch(self.hlr, batch, self.difficulty_map)
        logits = self.model(batch['item_ids'], batch['difficulties'], batch['correctness'], batch['time_gaps'], batch['text_embeds'], hlr_probs=hlr_probs, return_logits=True)
        return torch.sigmoid(logits / self.temp)


