"""HotpotQA slice -> hetero graphs. No answers are used here, so graphs carry no label information."""
from __future__ import annotations

import hashlib, re
import torch
from torch_geometric.data import HeteroData

EDGES = [("entity", "co_occur", "entity"), ("question", "q_ref", "entity"), ("entity", "q_ref_rev", "question"),
         ("agent", "manages", "entity"), ("entity", "managed_by", "agent"),
         ("question", "q2agent", "agent"), ("agent", "q2agent_rev", "question")]


def load_hotpotqa(split: str, start: int, end: int) -> list[dict]:
    """Rows [start, end) of a HotpotQA split (distractor setting), same source as graph_build/dataloaders.py."""
    from datasets import load_dataset
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor")[split]
    out = []
    for i in range(start, min(end, len(ds))):
        ex = ds[i]
        ctx = "\n\n".join(f"Title: {t}\n" + " ".join(s) for t, s in zip(ex["context"]["title"], ex["context"]["sentences"]))
        out.append({"id": str(ex["id"]), "question": ex["question"].strip(), "context": ctx,
                    "answer": ex["answer"].strip(), "type": ex.get("type", "")})
    return out


# ---------------- embedders ----------------
class HashEmbedder:
    """Offline, deterministic bag-of-words hashing embedder (tests / no sentence-transformers)."""
    def __init__(self, dim: int = 128):
        self.dim = dim

    def __call__(self, texts: list[str]) -> torch.Tensor:
        out = torch.zeros(len(texts), self.dim)
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 64) % 2 else -1.0
        return torch.nn.functional.normalize(out, dim=-1)


class STEmbedder:
    def __init__(self, name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(name, device="cpu")
        self.dim = self.m.get_sentence_embedding_dimension()

    def __call__(self, texts: list[str]) -> torch.Tensor:
        return self.m.encode(texts, convert_to_tensor=True, normalize_embeddings=True, batch_size=64).float().cpu()


# ---------------- entities ----------------
_CAP = re.compile(r"\b(?:[A-Z][\w'\-]*)(?:\s+(?:of|the|de|and|&)?\s*[A-Z][\w'\-]*)*|\b\d{3,4}\b")


def extract_entities(text: str, nlp=None, max_entities: int = 30) -> list[str]:
    """spaCy NER if `nlp` is given, else capitalised-span / year heuristic. Deduped, order of first mention."""
    if nlp is not None:
        found = [e.text.strip() for e in nlp(text).ents if len(e.text.strip()) > 1]
    else:
        found = [m.group(0).strip() for m in _CAP.finditer(text)]
        found = [f for f in found if len(f) > 2 and f.lower() not in {"title", "the", "this", "that"}]
    return list(dict.fromkeys(found))[:max_entities]


def build_graph(sample: dict, agent_x: torch.Tensor, embed, nlp=None, max_entities: int = 30) -> HeteroData:
    """question + entities + agents. Every agent links to every entity (no answer-dependent edges)."""
    q = sample["question"]
    paras = [p for p in sample["context"].split("\n\n") if p.strip()]
    ents = extract_entities(sample["context"] + "\n" + q, nlp, max_entities) or [q]
    A, E = agent_x.size(0), len(ents)
    x = embed([q] + ents)
    d = HeteroData()
    d["question"].x, d["entity"].x, d["agent"].x = x[:1], x[1:], agent_x.clone()

    low = [e.lower() for e in ents]
    pairs = {(i, j) for p in paras for i in range(E) for j in range(E)
             if i != j and low[i] in p.lower() and low[j] in p.lower()}
    ee = torch.tensor(sorted(pairs), dtype=torch.long).t() if pairs else torch.zeros(2, 0, dtype=torch.long)
    ei, ai = torch.arange(E), torch.arange(A)
    z_e, z_a = torch.zeros(E, dtype=torch.long), torch.zeros(A, dtype=torch.long)
    ag, en = ai.repeat_interleave(E), ei.repeat(A)
    ed = {EDGES[0]: ee, EDGES[1]: torch.stack([z_e, ei]), EDGES[2]: torch.stack([ei, z_e]),
          EDGES[3]: torch.stack([ag, en]), EDGES[4]: torch.stack([en, ag]),
          EDGES[5]: torch.stack([z_a, ai]), EDGES[6]: torch.stack([ai, z_a])}
    for k, v in ed.items():
        d[k].edge_index = v
    d.question_type, d.question_text, d.answer_text, d.qid = sample.get("type", ""), q, sample["answer"], sample["id"]
    return d


def agent_features(agents, embed) -> torch.Tensor:
    """One vector per agent from 'model + role prompt', so the same role on two backbones differs."""
    return embed([f"{a.model}. {a.prompt}" for a in agents])
