# AgentRouter - TriviaQA Run Information

- Experiment ID: 20261210T133721298216Z
- Repository: https://github.com/nghon4maeri/knowledge-graph-guided-LLM-router-for-collaborative-multi-agent-question-answering.git
- Repository commit: 13fc07f5b260d25a2b6b6d232f5b693c3c1dfb61
- Trainer SHA-256: a81c9df2d41566053910cc661f481d6952c6e34165708201f868aec6f5088075
- Dataset: mandarjoshi/trivia_qa
- Dataset configuration: rc
- Dataset revision: 0f7faf33a3908546c6fd5b73a660e0f8ff173c2f
- Train / Val / Test: 300 / 100 / 100
- Number of agents: 24
- Answer cache pairs: 12000
- Answer cache SHA-256: 700ddf85991a4909f58b8423a7cce5e318f250c8c34ca7600b77a454f15fb760
- Router device: cuda
- Random seeds: [42, 43, 44]

## Backbone configuration

| Backbone | Actual model | Revision | Engine |
|---|---|---|---|
| BACKBONE::qwen2p5_7b_turbo | Qwen/Qwen2.5-7B-Instruct | a09a35458c702b33eeacc393d103063234e8bc28 | vLLM 0.11.2 |
| BACKBONE::llama3_8b_lite | NousResearch/Meta-Llama-3-8B-Instruct | 53346005fb0ef11d3b6a83b12c895cca40156b6c | vLLM 0.11.2 |
| BACKBONE::gpt_oss_20b | tiiuae/Falcon3-7B-Instruct | 1e57a0ecd176c7c139f289c60a74e57f887c3dfb | vLLM 0.11.2 |
| BACKBONE::mixtral_8x7b | mistralai/Mistral-7B-Instruct-v0.3 | c170c708c41dac9275d15a8fff4eca08d52bab71 | vLLM 0.11.2 |

## Router hyperparameters

| Parameter | Requested value |
|---|---|
| hid_dim | 256 |
| layers | 2 |
| lr | 0.0001 |
| optimizer | AdamW |
| weight_decay | 0.0001 |
| gradient_clip | 1.0 |
| target_tau | 0.25 |
| label_smooth | 0.001 |
| epochs | 20 |
| shuffle | True |
| use_instance_norm | 1 |
| topk_eval | 24 |
| use_llm | 0 |
| eval_allow_llm | 0 |
| seeds | [42, 43, 44] |

## Differences from the paper

The automatically generated Mixtral row was corrected using the actual model in `experiment_config.json` and `cache_validation_summary.json`.

| Component | Paper | Reproduction |
|---|---|---|
| Train size | 500 | 300 |
| Agent-entity edges | LLM-based | Heuristic |
| Backbone inference | Together AI | Local vLLM |
| Qwen | API variant | Qwen2.5-7B-Instruct |
| Llama 3 | API variant | NousResearch public Llama 3 8B Instruct mirror |
| GPT-OSS-20B | Original checkpoint | Falcon3-7B-Instruct |
| Mixtral | Full model | Mistral-7B-Instruct-v0.3 (FP16) |
| Output token budget | 3000 | 128 / 4096 |
| Random variance | Published repeated runs | Three Router seeds using one cache |

## Evaluation protocol

- Checkpoint selection is intended to use validation F1 with the original trainer.
- K selected independently for each seed using validation F1.
- Smaller K selected in validation ties.
- Real test graph paths are not supplied during training or K selection.
- Final test evaluation is performed after all model-selection decisions are frozen.
- Best Agent selected on validation.
- Best LLM reported using both group and Raw-only definitions.
- Oracle is reported as an upper-bound diagnostic.

## Unverified hyperparameters

['weight_decay', 'gradient_clip']

See router_source_audit.txt and the per-seed effective configuration files.

## Important limitations

- The local agent pool differs from the original Together AI deployment.
- Training uses 300 rather than 500 examples.
- Agent-entity edges use heuristics rather than LLM-based edge selection.
- The three Router runs share one answer cache.
- Baseline variance across independent LLM generations was not measured.
- Validation was used as a temporary test placeholder during training and K selection.
- The final evaluation uses the real test split once per seed and sweeps all K values.
- Exact equivalence of agent strategies, optimizer, loss and graph implementation requires repository source-code audit.