import re
from collections import Counter, defaultdict


def _norm(s) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip())


def canon(s) -> str:
    return _norm(re.sub(r"[^a-z0-9 ]", "", _norm(s).lower()))


def clean_answer(text) -> str:
    """Role prompts make models reply with a (possibly fenced) JSON object {"answer": ...}; extract the answer.
    Plain text is returned stripped. Idempotent."""
    import json
    s = (text or "").strip()
    m = re.search(r"\{.*\}", s, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                for k in ("answer", "final_answer", "Answer"):
                    if isinstance(obj.get(k), (str, int, float)):
                        return str(obj[k]).strip()
        except ValueError:
            pass
    return re.sub(r"^```\w*|```$", "", s, flags=re.M).strip()


def exact_match(pred: str, gold: str) -> int:
    return int(canon(pred) == canon(gold))


def f1_score(pred: str, gold: str) -> float:
    ps, gs = canon(pred).split(), canon(gold).split()
    if not ps and not gs:
        return 1.0
    if not ps or not gs:
        return 0.0
    same = sum((Counter(ps) & Counter(gs)).values())
    if same == 0:
        return 0.0
    p, r = same / len(ps), same / len(gs)
    return 2 * p * r / (p + r + 1e-9)


def topk_indices(probs, k: int) -> list[int]:
    """Deterministic top-k: sort by (-prob, index). k <= 0 or k > A means all agents."""
    n = len(probs)
    k = n if (k is None or k <= 0 or k > n) else k
    return sorted(range(n), key=lambda i: (-float(probs[i]), i))[:k]


def aggregate_answers(answers: dict[str, str], probs: dict[str, float]) -> str:
    """Probability-weighted vote over canonicalised answers; returns the most common raw form of the winner."""
    weight, raw = defaultdict(float), defaultdict(list)
    for agent, ans in answers.items():
        if isinstance(ans, str) and ans.strip():
            key = canon(ans)
            weight[key] += float(probs.get(agent, 0.0))
            raw[key].append(ans)
    if not weight:
        return ""
    best = max(weight.items(), key=lambda kv: kv[1])[0]
    return Counter(raw[best]).most_common(1)[0][0]
