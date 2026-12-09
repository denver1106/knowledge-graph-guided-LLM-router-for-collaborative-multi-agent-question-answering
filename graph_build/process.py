# -*- coding: utf-8 -*-
import os, json, torch, asyncio, traceback
from typing import Any
from tqdm import tqdm

from .agents import AgentLLMConnector
from .utils import md5, normalize_space
from .pyg_utils import embed_nodes, to_hetero
from .builders import build_graph_qa

from concurrent.futures import ThreadPoolExecutor, as_completed



# ----------------- Utility functions -----------------
def _is_hf_dataset(obj):
    try:
        from datasets import Dataset
        return isinstance(obj, Dataset)
    except Exception:
        return False


def _take_first_n(ds, n):
    if _is_hf_dataset(ds):
        return ds.select(range(n))
    return ds[:n]


def _materialize(ds_obj):
    if _is_hf_dataset(ds_obj):
        return [ds_obj[i] for i in range(len(ds_obj))]
    return list(ds_obj)


# ----------------- Single-sample graph construction (synchronous) -----------------
def _build_one_sample(sample, args, nlp, embedder, agents):
    """Returns (graph_json, hetero_data)"""
    llm_connector = AgentLLMConnector(
        use_llm=bool(getattr(args, "use_llm", 1)),
        temperature=float(getattr(args, "llm_temp", 0.0)),
        max_tokens=int(getattr(args, "llm_max_tokens", 400)),
        model=getattr(args, "llm_model", None),
    )
    g = build_graph_qa(
        sample, nlp, embedder, agents, llm_connector,
        window_size=getattr(args, "window_size", 0),
        top_k_sem=getattr(args, "top_k_sem", 6),
        min_sim=getattr(args, "min_sim", 0.35),
    )
    if g is None:
        return None, None
    
    if not getattr(args, "out_pyg", ""):
        return g, None

    emb_map = embed_nodes(embedder if getattr(args, "embed", 1) else None, g, dim_hash=getattr(args, "hash_dim", 256))
    hetero = to_hetero(g, emb_map)
    return g, hetero


 
def process_dataset_parallel(ds, args, nlp, embedder, agents, max_workers: int = 4):
    """
    Parallel version: use a thread pool to build graphs concurrently
    """
    os.makedirs(args.out_json, exist_ok=True)
    save_pyg = bool(getattr(args, "out_pyg", ""))
    graphs = []  # store (exid, data_obj) pairs
    kept = 0

    n_total = len(ds)
    limit = getattr(args, "limit", None)
    if (not limit) or (limit <= 0) or (limit > n_total):
        limit = n_total
    print(f"[AutoLimit] dataset size = {n_total}, using limit = {limit}")

    subset = _take_first_n(ds, limit)
    samples = _materialize(subset)

    def worker(idx, sample):
        exid_raw = str(sample.get("id", "")).strip()
        try:
            exid = int(exid_raw)
        except Exception:
            exid = idx + 1  # fallback

        # Resume support: reuse already-built JSON if present on disk
        seq = f"{exid:06d}"
        q_norm = normalize_space(sample.get("question", ""))
        existing_path = os.path.join(args.out_json, f"{seq}_{md5(q_norm)}.graph.json")
        if os.path.exists(existing_path):
            if not save_pyg:
                return idx, exid, {"_cached": True}, None, True
            try:
                with open(existing_path, "r", encoding="utf-8") as f:
                    g = json.load(f)
                emb_map = embed_nodes(
                    embedder if getattr(args, "embed", 1) else None,
                    g,
                    dim_hash=getattr(args, "hash_dim", 256),
                )
                data_obj = to_hetero(g, emb_map)
                return idx, exid, g, data_obj, True
            except Exception:
                pass

        g, data_obj = _build_one_sample(sample, args, nlp, embedder, agents)
        return idx, exid, g, data_obj, False

    def _save_result(exid, g, data_obj, was_cached):
        nonlocal kept
        if g is None:
            return
        if not was_cached:
            # Write JSON atomically
            g.setdefault("meta", {})
            g["meta"]["example_id"] = int(exid)
            seq = f"{exid:06d}"
            fname = f"{seq}_{md5(g['question'])}.graph.json"
            tmp = os.path.join(args.out_json, f".tmp_{seq}.json")
            dst = os.path.join(args.out_json, fname)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(g, f, ensure_ascii=False)
            os.replace(tmp, dst)

        if save_pyg and data_obj is not None:
            # Attach example_id to PyG Data
            try:
                data_obj.example_id = int(exid)
            except Exception:
                pass
            graphs.append((exid, data_obj))
        kept += 1

    errors = 0
    if int(max_workers) <= 1:
        # Run directly on the main thread (preserves spaCy/Thinc GPU ContextVar!)
        pbar = tqdm(total=len(samples), desc="BuildGraphs", unit="sample")
        for i, s in enumerate(samples):
            try:
                idx, exid, g, data_obj, was_cached = worker(i, s)
                _save_result(exid, g, data_obj, was_cached)
            except Exception as e:
                errors += 1
                print(f"[Error] Sample {i} failed: {e}", flush=True)
                if errors <= 3:
                    traceback.print_exc()
            pbar.update(1)
        pbar.close()
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(worker, i, s): i for i, s in enumerate(samples)}
            pbar = tqdm(total=len(futures), desc="BuildGraphs", unit="sample")

            for fut in as_completed(futures):
                try:
                    idx, exid, g, data_obj, was_cached = fut.result()
                    _save_result(exid, g, data_obj, was_cached)
                except Exception as e:
                    errors += 1
                    print(f"[Error] Sample failed: {e}", flush=True)
                    if errors <= 3:
                        traceback.print_exc()
                pbar.update(1)

            pbar.close()

    if len(samples) > 0 and kept == 0:
        raise RuntimeError(
            f"All {len(samples)} samples failed ({errors} errors); 0 JSON graphs were created in {args.out_json}."
        )

    if save_pyg:
        # === Sort by id before saving ===
        graphs.sort(key=lambda x: x[0])
        graphs_in_order = [obj for _, obj in graphs]

        torch.save(graphs_in_order, args.out_pyg)
        print(f"[OK] Saved {len(graphs_in_order)} graphs (ordered by id) -> {args.out_pyg}")
    else:
        print(f"[OK] Built/verified {kept} JSON graphs (skipped raw .pt export)")
    print(f"[Info] JSON graphs dir: {args.out_json}")


# ----------------- Async concurrent entry -----------------
async def process_dataset(ds, args, nlp, embedder, agents):
    os.makedirs(args.out_json, exist_ok=True)
    graphs, kept = [], 0

    n_total = len(ds)
    limit = getattr(args, "limit", None)
    if (not limit) or (limit <= 0) or (limit > n_total):
        limit = n_total
    print(f"[AutoLimit] dataset size = {n_total}, using limit = {limit}")

    subset = _take_first_n(ds, limit)
    samples = _materialize(subset)

    # Added: concurrency and thread pool limits (can be passed via CLI)
    max_concurrency = int(getattr(args, "max_concurrency", 8))   # controls number of concurrent workers
    max_workers     = int(getattr(args, "max_workers", max_concurrency))  # controls thread pool size
    sem = asyncio.Semaphore(max_concurrency)
    executor = ThreadPoolExecutor(max_workers=max_workers)

    async def worker(idx, sample):
        exid_raw = str(sample.get("id", "")).strip()
        try:
            exid = int(exid_raw)
        except Exception:
            exid = idx + 1

        # Key: rate limiting
        async with sem:
            loop = asyncio.get_running_loop()
            # Run the entire single-sample build in thread pool (keeps original synchronous implementation)
            g, data_obj = await loop.run_in_executor(
                executor, _build_one_sample, sample, args, nlp, embedder, agents
            )
            return idx, exid, g, data_obj

    tasks = [asyncio.create_task(worker(i, s)) for i, s in enumerate(samples)]
    pbar = tqdm(total=len(tasks), desc="BuildGraphs", unit="sample")

    for fut in asyncio.as_completed(tasks):
        try:
            idx, exid, g, data_obj = await fut
            if g is None:
                pbar.update(1); continue

            g.setdefault("meta", {}); g["meta"]["example_id"] = int(exid)
            seq = f"{exid:06d}"
            fname = f"{seq}_{md5(g['question'])}.graph.json"
            tmp = os.path.join(args.out_json, f".tmp_{seq}.json")
            dst = os.path.join(args.out_json, fname)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(g, f, ensure_ascii=False)

            os.replace(tmp, dst)

            try:
                data_obj.example_id = int(exid)
            except Exception:
                pass

            graphs.append((exid, data_obj))
            kept += 1
        except Exception as e:
            print("Error while processing sample:", e)
        pbar.update(1)

    pbar.close()
    graphs.sort(key=lambda x: x[0])
    graphs_in_order = [obj for _, obj in graphs]
    torch.save(graphs_in_order, args.out_pyg)
    print(f"[OK] Saved {len(graphs_in_order)} graphs (ordered by id) -> {args.out_pyg}")
    print(f"[Info] JSON graphs dir: {args.out_json}")


# ----------------- Sequential run entry -----------------
def process_dataset(ds, args, nlp, embedder, agents):
    os.makedirs(args.out_json, exist_ok=True)
    graphs = []     # store (exid, data_obj) pairs
    kept = 0

    n_total = len(ds)
    limit = getattr(args, "limit", None)
    if (not limit) or (limit <= 0) or (limit > n_total):
        limit = n_total
    print(f"[AutoLimit] dataset size = {n_total}, using limit = {limit}")

    subset = _take_first_n(ds, limit)
    samples = _materialize(subset)

    pbar = tqdm(total=len(samples), desc="BuildGraphs", unit="sample")

    for idx, sample in enumerate(samples):
        exid_raw = str(sample.get("id", "")).strip()
        try:
            exid = int(exid_raw)
        except Exception:
            exid = idx + 1  # fallback

        try:
            g, data_obj = _build_one_sample(sample, args, nlp, embedder, agents)
            if g is None:
                pbar.update(1)
                continue

            # Write example_id into JSON
            g.setdefault("meta", {})
            g["meta"]["example_id"] = int(exid)

            # JSON files named by id (files will naturally sort numerically)
            seq = f"{exid:06d}"
            fname = f"{seq}_{md5(g['question'])}.graph.json"
            tmp = os.path.join(args.out_json, f".tmp_{seq}.json")
            dst = os.path.join(args.out_json, fname)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(g, f, ensure_ascii=False)
            os.replace(tmp, dst)

            # Also write id into data_obj for tracing/resorting after loading
            try:
                data_obj.example_id = int(exid)
            except Exception:
                pass

            # Save as (exid, data_obj)
            graphs.append((exid, data_obj))
            kept += 1
        except Exception as e:
            print("Error while processing sample:", e)

        pbar.update(1)

    pbar.close()

    # === Sort by id before saving ===
    graphs.sort(key=lambda x: x[0])                 # x = (exid, data_obj)
    graphs_in_order = [obj for _, obj in graphs]    # only take data_obj; order is by id

    torch.save(graphs_in_order, args.out_pyg)
    print(f"[OK] Saved {len(graphs_in_order)} graphs (ordered by id) -> {args.out_pyg}")
    print(f"[Info] JSON graphs dir: {args.out_json}")
