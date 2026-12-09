"""Slim RouterGNN: same computation and parameter names as the original, minus dead layers.

forward(data) -> {"logits": [A], "task_logits": [A], "p_task": [A], "type_id": int | None}
  data["question"].x [1,D], data["entity"].x [E,D], data["agent"].x [A,D], data.question_type: str | None
The number of agents A is free (12, 24, ...): nothing here depends on the backbone x role grid.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import HGTConv, Linear


class RouterGNN(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int, num_layers: int, metadata,
                 type_vocab: list[str] | None = None, dropout: float = 0.2,
                 heads: int = 2, use_instance_norm: bool = False, logit_noise_std: float = 0.0):
        super().__init__()
        self.use_instance_norm = use_instance_norm
        self.logit_noise_std = logit_noise_std
        self.type_vocab = list(dict.fromkeys(t.strip().lower() for t in (type_vocab or [])))
        self._type_index = {t: i for i, t in enumerate(self.type_vocab)}

        self.lin_q, self.lin_e, self.lin_a = (Linear(in_dim, hid_dim) for _ in range(3))
        self.convs = nn.ModuleList(
            HGTConv(hid_dim, hid_dim, metadata=metadata, heads=heads) for _ in range(num_layers))
        self.dropout = nn.Dropout(dropout)

        # main head: q (.) a
        self.head_q, self.head_a = nn.Linear(hid_dim, hid_dim), nn.Linear(hid_dim, hid_dim)
        self.scorer = nn.Linear(hid_dim, 1)
        # type head: type (.) a ; falls back to a projection of the question when type unknown
        self.type_emb = nn.Embedding(max(len(self.type_vocab), 1), hid_dim)
        self.type_proj = nn.Linear(hid_dim, hid_dim)
        self.head_t = nn.Linear(hid_dim, hid_dim)
        self.scorer_t = nn.Linear(hid_dim, 1)

    def _type_id(self, raw) -> int | None:
        if isinstance(raw, str) and raw.strip():
            return self._type_index.get(raw.strip().lower())
        return None

    def forward(self, data: HeteroData) -> dict:
        x = {"question": self.lin_q(data["question"].x),
             "entity": self.lin_e(data["entity"].x),
             "agent": self.lin_a(data["agent"].x)}
        for conv in self.convs:
            x = {k: self.dropout(v) for k, v in conv(x, data.edge_index_dict).items()}
        q, a = x["question"], x["agent"]
        ah = self.head_a(a)

        h = self.dropout(torch.tanh(self.head_q(q).expand_as(a) * ah))
        logits = self.scorer(h).squeeze(-1)

        type_id = self._type_id(getattr(data, "question_type", None))
        if type_id is not None:
            t_vec = self.type_emb(torch.tensor([type_id], device=q.device)).squeeze(0)
        else:
            t_vec = self.type_proj(q.squeeze(0))
        ht = self.dropout(torch.tanh(self.head_t(t_vec).unsqueeze(0).expand_as(ah) * ah))
        task_logits = self.scorer_t(ht).squeeze(-1)

        if self.use_instance_norm:
            logits = (logits - logits.mean()) / (logits.std(unbiased=False) + 1e-6)
        if self.training and self.logit_noise_std > 0:
            logits = logits + torch.randn_like(logits) * self.logit_noise_std

        return {"logits": logits, "task_logits": task_logits,
                "p_task": torch.softmax(task_logits, -1), "type_id": type_id}
