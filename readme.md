# AgentRouter

---

## Table of Contents

- [Overview](#overview)
- [Dependencies](#dependencies)
- [Environment](#environment)
- [Build Graph](#build-graph)
- [Train Router](#train-router)

---

## Overview

### Nodes

- `question`: one node per sample
- `entity`: extracted by NER from context text
- `agent`: fixed 4 roles — `retriever / reasoner / validator / explainer`

### Edges

- **Static**
  - `entity ↔ entity` (co_occur)
  - `question ↔ entity` (q_ref / support)
  - `agent → entity` (manages)
  - `entity → agent` (managed_by)
- **Trainable**
  - `question → agent` (q2agent) and reverse (q2agent_rev)

---

### Objective

- Learn the routing distribution from question → agent to improve answer accuracy.

---

## Dependencies

### Step 1: Create Virtual Environment

```bash
conda create -n GraphRAG python=3.11 -y
conda activate GraphRAG
```

### Step 2: Install Requirements

```bash
pip install -r requirements.txt
```

### Step 3: Download spaCy Model

```bash
python -m spacy download en_core_web_trf
```

---

## Environment

Set up environment variables for LLM usage:

```bash
export OPENAI_API_KEY="sk-..."   #OpenAI API Key
```

## Build Graph

### HotpotQA Example

```bash
python scripts/build_graph_all.py \
  --task hotpotqa \
  --split validation \
  --limit 100 \
  --out_json data/hotpotqa_json \
  --out_pyg  data/hotpotqa_pyg.pt \
  --embed 1 \
  --use_llm 1
```

### 2Wiki Example

```bash
python scripts/build_graph_all.py \
  --task 2wiki \
  --split train \
  --limit 100 \
  --out_json data/2wiki_json \
  --out_pyg  data/2wiki_pyg.pt \
  --embed 1 \
  --use_llm 1
```

### Output Files

- out_json/ — one JSON graph per sample
- out_pyg.pt — list of PyG HeteroData graphs for all samples in the split

---

## Train Router

If you want to add question type to question. Then using code below:

### enrich_question_type.py / enrich_question_type_llm.py

Adds a `"question type"` field to your already **processed JSON graphs**

```bash
    python enrich_question_type.py \
    --dataset 2wiki \
    --in_dir /path/to/in_jsons \
    --out_dir /path/to/out_jsons \
    --split train \
    --index_base 0 \
    --verify_n 5 # print first 5 graph information to check
```

```bash
    python enrich_qtype_with_gpt.py \
    --in_dir /path/to/in_jsons \
    --out_dir /path/to/out_jsons
```

### Re-embed JSON graphs and save ordered .pt

```bash
python reembed_json_to_pt.py \
      --json_dir path/to/json_graphs \
      --out_pt  path/to/output/graphs_ordered.pt \
      --embed 1 \
      --model_name bert-base-uncased \
      --pooling mean \
      --max_length 256 \
      --batch_size 64 \
      --device auto \
      --hash_dim 256 \
      --verify_n 5
```

### Training Example: 2Wiki

```bash
python scripts/train_router.py \
  --pt_path data/2wiki_train_pyg.pt \
  --json_dir data/2wiki_train_json \
  --val_pt_path data/2wiki_val_pyg.pt \
  --val_json_dir data/2wiki_val_json \
  --test_pt_path data/2wiki_test_pyg.pt \
  --test_json_dir data/2wiki_test_json \
  --out_dir runs/2wiki_router \
  --epochs 5 \
  --hid_dim 128 \
  --layers 2 \
  --use_llm 1 \
  --dataset 2wiki

```

### Evaluation only

```bash
python scripts/train_router.py \
  --eval_only \
  --resume runs/2wiki_router/router.ckpt.pt \
  --pt_path data/2wiki_train_pyg.pt \
  --json_dir data/2wiki_train_json \
  --val_pt_path data/2wiki_val_pyg.pt \
  --val_json_dir data/2wiki_val_json \
  --test_pt_path data/2wiki_test_pyg.pt \
  --test_json_dir data/2wiki_test_json \
  --eval_split both \
  --out_dir runs/2wiki_eval

```
