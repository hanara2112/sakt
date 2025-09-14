import json
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from .embeddings import TextEmbeddingService


class QuestionBank:
    def __init__(self, json_path: str) -> None:
        with open(json_path, 'r') as f:
            self.data = json.load(f)
        self.items = sorted(self.data, key=lambda x: int(x['id']))
        self.id2idx = {str(x['id']): i for i, x in enumerate(self.items)}
        self.idx2id = {i: str(x['id']) for i, x in enumerate(self.items)}

        diffs = {'easy': 0, 'medium': 1, 'hard': 2}
        self.item_difficulty = np.array([diffs.get(x.get('difficulty','easy').lower(), 0) for x in self.items], dtype=np.int64)
        self.texts = [x['question'] for x in self.items]

    def __len__(self) -> int:
        return len(self.items)


class SAKTDataset(Dataset):
    def __init__(self,
                 bank: QuestionBank,
                 seq_len: int = 50,
                 num_sequences: int = 1000,
                 correct_rate: float = 0.75,
                 seed: int = 42,
                 emb_service: TextEmbeddingService = None,
                 allowed_item_indices: Optional[List[int]] = None) -> None:
        rng = np.random.RandomState(seed)
        self.bank = bank
        self.seq_len = seq_len
        self.num_sequences = num_sequences
        self.correct_rate = correct_rate
        self.emb_service = emb_service or TextEmbeddingService()

        ids = [str(x['id']) for x in bank.items]
        self.text_embeds = np.array(self.emb_service.encode_texts(ids, bank.texts), dtype=np.float32)

        if allowed_item_indices is None:
            allowed_item_indices = list(range(len(bank)))
        allowed_item_indices = np.array(allowed_item_indices, dtype=np.int64)
        allowed_diffs = bank.item_difficulty[allowed_item_indices]

        self.item_ids = np.zeros((num_sequences, seq_len), dtype=np.int64)
        self.difficulties = np.zeros((num_sequences, seq_len), dtype=np.int64)
        self.correctness = np.zeros((num_sequences, seq_len), dtype=np.float32)
        self.time_gaps = np.zeros((num_sequences, seq_len), dtype=np.int64)
        for s in range(num_sequences):
            for t in range(seq_len):
                # sample within allowed items
                sel_idx = rng.randint(0, len(allowed_item_indices))
                idx = int(allowed_item_indices[sel_idx])
                self.item_ids[s, t] = idx
                self.difficulties[s, t] = int(self.bank.item_difficulty[idx])
                gap = rng.randint(0, 60)
                self.time_gaps[s, t] = gap
                base = correct_rate - 0.15 * (self.difficulties[s, t] == 2) - 0.05 * (self.difficulties[s, t] == 1)
                self.correctness[s, t] = 1.0 if rng.rand() < np.clip(base, 0.1, 0.95) else 0.0

    def __len__(self) -> int:
        return self.num_sequences

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ids = torch.tensor(self.item_ids[idx], dtype=torch.long)
        diffs = torch.tensor(self.difficulties[idx], dtype=torch.long)
        corr = torch.tensor(self.correctness[idx], dtype=torch.float32)
        gaps = torch.tensor(self.time_gaps[idx], dtype=torch.long)
        text = torch.tensor(self.text_embeds[self.item_ids[idx]], dtype=torch.float32)
        return {
            'item_ids': ids,
            'difficulties': diffs,
            'correctness': corr,
            'time_gaps': gaps,
            'text_embeds': text,
        }


def create_dataloaders(json_path: str,
                       batch_size: int = 32,
                       seq_len: int = 50,
                       num_sequences: int = 2000,
                       correct_rate: float = 0.75,
                       seed: int = 42,
                       split_type: str = 'sequence',
                       item_holdout_frac: float = 0.2) -> Tuple[DataLoader, DataLoader, QuestionBank]:
    bank = QuestionBank(json_path)
    rng = np.random.RandomState(seed)

    if split_type == 'item':
        num_items = len(bank)
        indices = np.arange(num_items)
        rng.shuffle(indices)
        n_val_items = max(1, int(item_holdout_frac * num_items))
        val_items = indices[:n_val_items].tolist()
        train_items = indices[n_val_items:].tolist()
        train_ds = SAKTDataset(bank, seq_len=seq_len, num_sequences=num_sequences, correct_rate=correct_rate, seed=seed, allowed_item_indices=train_items)
        val_ds = SAKTDataset(bank, seq_len=seq_len, num_sequences=max(1, int(num_sequences * 0.2)), correct_rate=correct_rate, seed=seed+1, allowed_item_indices=val_items)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        return train_loader, val_loader, bank

    # default: sequence split
    ds = SAKTDataset(bank, seq_len=seq_len, num_sequences=num_sequences, correct_rate=correct_rate, seed=seed)
    n_train = int(0.8 * len(ds))
    n_val = len(ds) - n_train
    train_ds, val_ds = torch.utils.data.random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(seed))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, bank
