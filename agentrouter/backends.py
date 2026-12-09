"""Agent answer backends. One agent = one LLM call (role prompt as system instruction), as in the original.

All backends share a disk cache keyed by (model, role, question), so every answer is paid for once.
"""
from __future__ import annotations

import hashlib, json, os, random, threading, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .metrics import clean_answer


@dataclass(frozen=True)
class Agent:
    id: str       # e.g. "gemma_26b_a4b::cot"
    model: str    # API model id
    role: str
    prompt: str   # role system prompt


def build_agents(roles_path: str, backbones: dict[str, str], roles: list[str]) -> list[Agent]:
    """12-agent grid from prompts/roles.json: one prompt per role (shared by all backbones) x given backbones."""
    with open(roles_path, encoding="utf-8") as f:
        prompts = {}
        for a in json.load(f):
            prompts.setdefault(a["role"], a["prompt"])
    return [Agent(f"{bb}::{r}", model, r, prompts[r]) for bb, model in backbones.items() for r in roles]


def cache_key(model: str, role: str, question: str) -> str:
    return hashlib.sha1(f"{model}\x00{role}\x00{question}".encode()).hexdigest()


class AnswerCache:
    def __init__(self, path: str):
        self.path, self._d, self._lock = path, {}, threading.Lock()
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line); self._d[r["key"]] = r["answer"]
                    except Exception:
                        pass

    def get(self, key):
        return self._d.get(key)

    def put(self, key, answer, meta=None):
        with self._lock:
            self._d[key] = answer
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "answer": answer, **(meta or {})}, ensure_ascii=False) + "\n")


class RateLimiter:
    """Sliding 60 s window on requests and tokens, plus a per-run request cap (RPM / TPM / RPD)."""
    def __init__(self, rpm=30, tpm=16000, rpd=14400, clock=time.monotonic, sleep=time.sleep):
        self.rpm, self.tpm, self.rpd = rpm, tpm, rpd
        self.win, self.day, self.clock, self.sleep = deque(), 0, clock, sleep
        self.lock = threading.Lock()

    def acquire(self, tokens: int):
        tokens = min(tokens, self.tpm)  # a single oversize request must still be able to pass
        while True:
            with self.lock:
                now = self.clock()
                while self.win and now - self.win[0][0] >= 60:
                    self.win.popleft()
                if self.day >= self.rpd:
                    raise RuntimeError(f"daily request limit reached ({self.rpd})")
                if len(self.win) < self.rpm and sum(t for _, t in self.win) + tokens <= self.tpm:
                    self.win.append((now, tokens)); self.day += 1
                    return
                wait = max(0.05, 60 - (now - self.win[0][0])) if self.win else 0.05
            self.sleep(min(wait, 5))


class CallBudgetExceeded(RuntimeError):
    pass


class Backend:
    """Subclass and implement _call(agent, question, context) -> str."""
    def __init__(self, cache: AnswerCache | None = None, max_calls: int | None = None, workers: int = 4):
        self.cache, self.max_calls, self.workers = cache, max_calls, workers
        self.calls = 0
        self._lock = threading.Lock()

    def _call(self, agent: Agent, question: str, context: str) -> str:
        raise NotImplementedError

    def answer(self, agent: Agent, question: str, context: str = "") -> str:
        key = cache_key(agent.model, agent.role, question)
        if self.cache and (hit := self.cache.get(key)) is not None:
            return clean_answer(hit)
        with self._lock:
            if self.max_calls is not None and self.calls >= self.max_calls:
                raise CallBudgetExceeded(f"max_calls={self.max_calls} reached; rerun to resume from cache")
            self.calls += 1
        ans = clean_answer(self._call(agent, question, context))
        if self.cache:
            self.cache.put(key, ans, {"agent": agent.id, "role": agent.role, "model": agent.model})
        return ans

    def answer_all(self, agents: list[Agent], question: str, context: str = "") -> dict[str, str]:
        with ThreadPoolExecutor(self.workers) as ex:
            futs = {a.id: ex.submit(self.answer, a, question, context) for a in agents}
            return {k: f.result() for k, f in futs.items()}

    def pending(self, agents, questions) -> int:
        """Dry run: calls still needed (cache misses) for these questions."""
        return sum(1 for q in questions for a in agents
                   if not (self.cache and self.cache.get(cache_key(a.model, a.role, q)) is not None))


class SyntheticBackend(Backend):
    """Offline: agent answers 'gold' with probability skill[role, backbone], else a wrong string. For tests."""
    def __init__(self, gold: dict[str, str], skill: dict[str, float], seed: int = 0, **kw):
        super().__init__(**kw); self.gold, self.skill, self.seed = gold, skill, seed

    def _call(self, agent, question, context):
        h = int(hashlib.sha1(f"{self.seed}|{agent.id}|{question}".encode()).hexdigest(), 16) % 10_000 / 10_000
        return self.gold[question] if h < self.skill.get(agent.id, 0.5) else f"wrong {agent.id}"


SYSTEM_SUFFIX = ("\n\nReturn ONLY the final answer as the shortest exact entity or phrase "
                 "(at most 20 words). No explanation.")


class GeminiBackend(Backend):
    """Gemma (or Gemini) through google-genai. Key from GEMINI_API_KEY (never stored).

    Accounting: `stats` counts every HTTP request (retries included), so it matches the provider dashboard.
    `max_calls` therefore caps *requests*, not logical agent calls. After `streak_pause_after` consecutive
    failures (e.g. a 503 "high demand" window) all workers pause for `pause_s` instead of each retrying alone.
    """
    def __init__(self, limiter: RateLimiter | None = None, thinking_level: str | None = "minimal",
                 max_output_tokens: int = 256, retries: int = 8, streak_pause_after: int = 3, pause_s: float = 60.0,
                 client=None, types=None, sleep=time.sleep, clock=time.monotonic, **kw):
        super().__init__(**kw)
        if client is None:  # lazy: google libs are not needed for offline tests
            from google import genai
            from google.genai import types as _types
            client, types = genai.Client(), _types
        self._client, self._types, self._sleep, self._clock = client, types, sleep, clock
        self.limiter = limiter or RateLimiter()
        self.thinking_level, self.max_out, self.retries = thinking_level, max_output_tokens, retries
        self.streak_pause_after, self.pause_s = streak_pause_after, pause_s
        self.max_requests, self.max_calls = self.max_calls, None  # cap requests (below), not logical calls
        self.usage = {"prompt": 0, "output": 0, "thoughts": 0}
        self.stats = {"requests": 0, "ok": 0, "err_503": 0, "err_429": 0, "err_other": 0, "pauses": 0}
        self._streak, self._pause_until, self._slock = 0, 0.0, threading.Lock()

    def _wait_if_paused(self):
        while True:
            with self._slock:
                left = self._pause_until - self._clock()
            if left <= 0:
                return
            self._sleep(min(left, 5.0))

    def _record_failure(self, e: Exception):
        msg = f"{type(e).__name__} {e}"
        with self._slock:
            key = "err_503" if ("503" in msg or "UNAVAILABLE" in msg) else \
                  "err_429" if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) else "err_other"
            self.stats[key] += 1
            self._streak += 1
            if self._streak >= self.streak_pause_after and self._pause_until <= self._clock():
                self._pause_until = self._clock() + self.pause_s
                self.stats["pauses"] += 1
                self._streak = 0

    def _call(self, agent, question, context):
        user = f"Context:\n{context}\n\nQuestion: {question}" if context else f"Question: {question}"
        est = (len(agent.prompt) + len(user)) // 3 + self.max_out  # conservative: ~3 chars/token
        t = self._types
        cfg = dict(system_instruction=agent.prompt + SYSTEM_SUFFIX, temperature=0.0, max_output_tokens=self.max_out)
        if self.thinking_level:
            cfg["thinking_config"] = t.ThinkingConfig(thinking_level=self.thinking_level)
        for attempt in range(self.retries + 1):
            self._wait_if_paused()
            with self._slock:
                if self.max_requests is not None and self.stats["requests"] >= self.max_requests:
                    raise CallBudgetExceeded(f"max_calls={self.max_requests} requests reached; rerun to resume from cache")
                self.stats["requests"] += 1
            self.limiter.acquire(est)
            try:
                r = self._client.models.generate_content(model=agent.model, contents=user,
                                                         config=t.GenerateContentConfig(**cfg))
                u = getattr(r, "usage_metadata", None)
                with self._slock:
                    self.stats["ok"] += 1
                    self._streak = 0
                    if u:
                        self.usage["prompt"] += getattr(u, "prompt_token_count", 0) or 0
                        self.usage["output"] += getattr(u, "candidates_token_count", 0) or 0
                        self.usage["thoughts"] += getattr(u, "thoughts_token_count", 0) or 0
                return (r.text or "").strip()
            except Exception as e:
                self._record_failure(e)
                if attempt == self.retries:
                    raise
                # transient (503 / 429): per-call backoff on top of the shared pause, up to ~60 s with jitter
                self._sleep(min(60.0, 2.0 * 2 ** attempt) * (0.75 + 0.5 * random.random()))
