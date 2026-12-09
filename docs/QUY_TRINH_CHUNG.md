# Quy trình chung tái lập AgentRouter

Cập nhật: 2026-12-08 · Người soạn: Nam

Cả nhóm tái lập Bảng 2 của paper AgentRouter (ACL 2026, `reference/2026.acl-long.33.pdf`) trên 4 dataset bằng **một pipeline chung, chạy trên Kaggle GPU (2× T4)**. Mục tiêu là kết quả các dataset so sánh được với nhau và với paper. Pipeline chuẩn là code gốc cộng các sửa lỗi trong PR #1 (vLLM offline). PR #2 (`agentrouter/`) giữ làm thí nghiệm phụ, không đưa vào bảng chính.

Vì tài nguyên có hạn và cần kết quả sớm, nhóm chạy **bản rút gọn**: 300 mẫu train và graph dựng bằng heuristic. Phần "Khác paper" ở cuối file liệt kê mọi điểm lệch so với paper.

---

## 1. Phân công

| Dataset | Bước 1–3 (graph) | Trạng thái |
| --- | --- | --- |
| HotpotQA | Long | Xong bước 1–3 ([Kaggle](https://www.kaggle.com/datasets/namnguynnnn/agentrouter-hotpotqa-graphs), Nam dựng local); chờ bước 4 |
| 2WikiMultihopQA | Huy | Xong bước 1–3 ([Kaggle](https://www.kaggle.com/datasets/namnguynnnn/agentrouter-2wiki-graphs), Nam dựng local); chờ bước 4 |
| NewsQA | Nam | Xong bước 1–3 ([Kaggle](https://www.kaggle.com/datasets/namnguynnnn/agentrouter-newsqa-graphs)); chờ bước 4 |
| TriviaQA | Denver | Xong bước 1–3 ([Kaggle](https://www.kaggle.com/datasets/namnguynnnn/agentrouter-triviaqa-graphs), Nam dựng local); chờ bước 4. PR #7 của Denver chưa merge |

Bước 4 (sinh câu trả lời bằng vLLM) **chia theo backbone, không chia theo dataset**. Mỗi người dùng tài khoản Kaggle của mình và chạy một backbone cho cả 4 dataset. Cách này chỉ cần nạp mỗi model 4 lần thay vì 16 lần, và cộng dồn được quota GPU của nhiều tài khoản.

| Người | Backbone (chạy cho cả 4 dataset) |
| --- | --- |
| Huy | Mixtral (hoặc model thay thế, xem mục 3) |
| Long | gpt-oss-20b (hoặc model thay thế) |
| Nam | Qwen2.5-7B và Llama-3-8B |

---

## 2. Dữ liệu và chia split

Lấy mẫu theo chỉ số dòng như Phụ lục B.3 của paper, nhưng **train chỉ lấy 300 mẫu** thay vì 500. Không xáo trộn, không lấy thêm dòng để bù.

| Phần | Split gốc | `--start` → `--end` | Số mẫu | ID trong JSON |
| --- | --- | --- | --- | --- |
| train | `train` | 0 → 300 | 300 | 1–300 |
| val | `validation` | 0 → 100 | 100 | 501–600 |
| test | `validation` | 100 → 200 | 100 | 601–700 |

Tổng cộng 500 mẫu, tức 500 × 24 = **12.000 câu trả lời của agent cho mỗi dataset**.

| Dataset | Nguồn Hugging Face (`graph_build/dataloaders.py`) |
| --- | --- |
| HotpotQA | `hotpotqa/hotpot_qa`, cấu hình `distractor` |
| 2WikiMultihopQA | `framolfese/2WikiMultihopQA` |
| NewsQA | `elsayed2002/newsqa-dataset` |
| TriviaQA | `mandarjoshi/trivia_qa`, cấu hình `rc`; chỉ tải parquet đầu tiên của mỗi split (~635 MB thay vì 9 GB) |

- Tập test giữ nguyên slice của paper (`validation[100:200]`) để số liệu so được với Bảng 2.
- Val chỉ dùng để chọn checkpoint và chọn K. Test chỉ chạy một lần ở cuối.
- **NewsQA lấy theo số câu có đáp án, không theo slice cố định.** NewsQA có nhiều câu không có đáp án; cắt `[0:300]`, `[0:100]`, `[100:200]` rồi lọc chỉ còn 234 / 65 / 68 mẫu. Nhóm chọn lấy **N câu có đáp án đầu tiên** tính từ `--start` (dùng `--limit N`, không dùng `--end`), test bắt đầu ngay sau dòng val cuối cùng:

    | Phần | `--split` | `--start` | `--limit` | Dòng gốc | ID |
    | --- | --- | --- | --- | --- | --- |
    | train | train | 0 | 300 | 0–394 | 1–395 |
    | val | validation | 0 | 100 | 0–147 | 501–648 |
    | test | validation | 148 | 100 | 149–283 | 650–784 |

    Cách này lệch slice test của paper (`validation[100:200]`), nên ghi vào bảng "Khác paper". HotpotQA, 2Wiki và TriviaQA không lọc mẫu nên vẫn dùng slice cố định.
- Nếu sau này còn giờ GPU, chạy bổ sung `train[300:500]` để đủ 500 mẫu như paper. Cache đã có sẽ được giữ lại, không phải chạy lại.

---

## 3. Cấu hình chuẩn

Mọi dataset dùng đúng 24 agent trong `prompts/roles.json` (4 backbone × 6 chiến lược: raw, cot, sc, mad, react_reflect, summary). Ai muốn đổi giá trị nào phải báo cả nhóm và chạy lại cho mọi dataset.

### Backbone trên Kaggle 2× T4

T4 không hỗ trợ bf16 và không có kernel 4-bit nhanh, nên các model chạy fp16 và chia đều trên 2 card (`--tensor_parallel_size 2`).

| Backbone ID | Model Hugging Face | Định dạng trên T4 | Trạng thái |
| --- | --- | --- | --- |
| `BACKBONE::qwen2p5_7b_turbo` | `Qwen/Qwen2.5-7B-Instruct` | fp16, 2 card | Chạy được, cần sửa dtype trong script |
| `BACKBONE::llama3_8b_lite` | `meta-llama/Meta-Llama-3-8B-Instruct` | fp16, 2 card | Chạy được, cần sửa dtype; model gated, cần `HF_TOKEN` |
| `BACKBONE::gpt_oss_20b` | `openai/gpt-oss-20b` | MXFP4 | **Phải chạy thử**: kernel MXFP4 có thể không hỗ trợ T4 |
| `BACKBONE::mixtral_8x7b` | `nm-testing/Mixtral-8x7B-Instruct-v0.1-W4A16-quantized` | 4-bit, 2 card | **Rủi ro cao**: khoảng 25 GB trên 32 GB, kernel 4-bit có thể không chạy trên T4 |

**Phương án dự phòng** (quyết định sau buổi chạy thử ở mục 5):
- Mixtral không chạy được → thay bằng `mistralai/Mistral-7B-Instruct-v0.3` (fp16, vẫn họ Mistral).
- gpt-oss không chạy được → thay bằng một model 7–8B của nhà phát triển khác, để vẫn giữ được 4 họ model khác nhau. Sự khác biệt giữa các họ là tiền đề của paper.
- Đổi model bằng `--model_map_json`, giữ nguyên backbone ID để không phải sửa `roles.json`.

### Sinh câu trả lời của agent

| Tham số | Giá trị | Ghi chú |
| --- | --- | --- |
| `--temperature` | 0.2 | Theo paper B.3; mặc định của script là 0.7, phải truyền vào |
| `--top_p` | 0.95 | Mặc định |
| `--max_tokens` | 128 | Đáp án tối đa 20 từ; đếm tỷ lệ output bị cắt, nếu vượt vài phần trăm thì tăng lên |
| `--max_tokens_oss` | 4096 | gpt-oss suy luận dài, 2048 dễ bị cắt trước khi ra đáp án |
| `--max_model_len` | 8192 (Mixtral: 4096) | Mixtral 4-bit còn rất ít chỗ cho KV cache |
| `--tensor_parallel_size` | 2 | 2× T4 |
| Context đưa cho agent | 3500 ký tự | `truncate()`, giữ như code gốc |

### Dựng graph

- NER: spaCy `en_core_web_trf`. Chạy spaCy trên GPU thì dùng `--max_workers 1`.
- Cạnh agent→entity: **`--use_llm 0`** (heuristic, không tốn tiền API). Ablation A3 sẽ cho biết loại cạnh này có quan trọng không.
- Embedding: `bert-base-uncased`, mean pooling, `max_length` 256. Node question phải được embed từ nội dung câu hỏi (sửa lỗi trong PR #1).

### RouterGNN

| Tham số | Giá trị | Nguồn |
| --- | --- | --- |
| `hid_dim` | 256 | Paper B.3 |
| `layers` | 2 | Paper B.3 |
| `lr` | 1e-4, AdamW, weight decay 1e-4, clip 1.0 | Paper B.3 |
| `target_tau` | 0.25 | Paper B.3 |
| `label_smooth` | 1e-3 | Paper B.3 |
| `epochs` | 20 | Mặc định của code; paper không ghi |
| `use_instance_norm` | 1 | Mặc định của code |
| `--shuffle` | Bật | Paper không ghi |

---

## 4. Chạy trên Kaggle

Các giới hạn dưới đây ghi theo trí nhớ, có thể đã thay đổi; kiểm tra lại trên trang Kaggle:
- Mỗi tài khoản có khoảng 30 giờ GPU mỗi tuần, mỗi session tối đa 12 giờ. Muốn dùng GPU, tài khoản phải xác minh số điện thoại.
- Chọn accelerator **GPU T4 ×2**. Không chọn P100, vì vLLM bản mới không hỗ trợ.
- Bật **Internet** để tải model, dataset và cài package. Thêm `HF_TOKEN` trong *Add-ons → Secrets* để tải Llama-3.

Cách tổ chức:
1. **Chạy nền**: dùng *Save Version → Save & Run All*, không chạy trong session tương tác. Output trong `/kaggle/working` được lưu lại khi chạy xong.
2. **Chia sẻ graph**: người làm bước 1–3 upload `data/<ds>/` thành một Kaggle Dataset riêng tư, rồi chia sẻ cho cả nhóm. Người chạy bước 4 gắn cả 4 dataset đó làm input.
3. **Chạy tiếp khi hết 12 giờ**: gắn output của version trước làm input, rồi copy file cache vào `/kaggle/working` trước khi chạy. Script tự bỏ qua những câu đã có trong cache.
4. **Tiết kiệm giờ GPU**: bước 1–3 của HotpotQA và 2Wiki chạy trên session CPU. NewsQA và TriviaQA có context dài, spaCy trf trên CPU sẽ rất chậm, nên dùng GPU. Bước 5–6 chạy trên CPU cũng được.

Long đã có kinh nghiệm chạy Kaggle bằng CLI (skill `kaggle-run` trong PR #2), nên nhờ Long dựng notebook Kaggle chung dựa trên notebook Colab của Huy.

---

## 5. Chạy thử trước (bắt buộc, khoảng 1 giờ GPU)

Trước khi chạy thật, mỗi người chạy backbone của mình bằng notebook [`notebooks/kaggle_pilot_vllm.ipynb`](../notebooks/kaggle_pilot_vllm.ipynb) (20 câu val NewsQA × 6 role). Cách dùng:

1. Tạo notebook mới trên Kaggle từ file này (*File → Import Notebook*), hoặc push bằng `kaggle kernels push --accelerator NvidiaTeslaT4`.
2. Accelerator **GPU T4 x2**, Internet **On**, thêm input `namnguynnnn/agentrouter-newsqa-graphs`.
3. Sửa `BACKBONES` ở cell cấu hình thành backbone của mình (ví dụ `["BACKBONE::mixtral_8x7b"]`). Cần model thay thế thì thêm vào `MODEL_MAP`.
4. *Save & Run All*. Kết quả ở `/kaggle/working/pilot/pilot_report.md`: tốc độ sinh, output bị cắt, tỷ lệ "No answer", EM/F1.

Notebook không `import torch` trước khi cài vLLM (cài vLLM thay torch trên đĩa; trộn hai bản sẽ lỗi).

**Kết quả chạy thử của Nam** (2026-12-09, Kaggle T4 ×2, vLLM 0.35.0, fp16, `tensor_parallel=2`, `max_tokens=128`, 17 phút cho cả notebook):

| Backbone | Model | Tốc độ sinh | Bị cắt | No answer | EM | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | `Qwen/Qwen2.5-7B-Instruct` | ~18.000 câu/giờ | 0/120 | 0% | 30,8 | 44,3 |
| Llama-3-8B | `NousResearch/Meta-Llama-3-8B-Instruct` (bản sao không gated, vì kernel chưa gắn `HF_TOKEN`) | ~16.000 câu/giờ | 0/120 | 0% | 24,2 | 43,3 |

- Mỗi lần nạp model mất khoảng 5 phút (tải + nạp lên 2 GPU).
- Tốc độ đo trên context NewsQA ngắn (~1.200 ký tự). HotpotQA, 2Wiki, TriviaQA có context dài hơn (tới 3500 ký tự sau khi cắt) nên sẽ chậm hơn. Ước lượng thô: 12.000 câu cho mỗi backbone mất khoảng 1–2 giờ GPU, tức Qwen + Llama tốn khoảng 2–4 giờ cho cả 4 dataset, thấp hơn nhiều so với quota.
- Trên 20 câu: 6 role cùng backbone trả lời giống hệt nhau ở 8/20 câu (Qwen) và 13/20 câu (Llama); cả 12 agent giống nhau ở 4/20 câu. Agent tốt nhất đạt F1 55,0, oracle của 12 agent đạt 69,5. Phần lớn sự khác biệt giữa các agent đến từ backbone, không phải từ role.

Huy (Mixtral) và Long (gpt-oss) chạy thử tương tự rồi điền thêm vào bảng. Sau đó chốt model thay thế (nếu cần) và quyết định có nâng train lên 500 hay không.

---

## 6. Pipeline từng bước

Chạy trên nhánh `main` (đã có PR #1 và #3). Các lệnh dùng biến `DS` (`hotpotqa`, `2wiki`, `newsqa` hoặc `triviaqa`).

```bash
DS=newsqa
D=data/$DS
RUN=runs/${DS}_router
```

**Bước 1. Dựng graph JSON** cho 3 phần (đổi `--split`, `--start`, `--end`, `--out_json` theo bảng split ở mục 2):

```bash
python -u scripts/build_graph_all.py --task $DS --split train --start 0 --end 300 \
  --out_json $D/train_json_raw --out_pyg "" --embed 0 --use_llm 0 \
  --device cuda --max_workers 1
```

**Bước 2. Gắn question type.** HotpotQA và 2Wiki lấy type có sẵn trong dataset. NewsQA và TriviaQA phân loại bằng gpt-4o-mini (cần `OPENAI_API_KEY`, chỉ 500 lượt gọi), hoặc bỏ qua bước này; khi không có type, model tự dùng `type_proj` từ câu hỏi.

```bash
# HotpotQA / 2Wiki (val và test dùng --split validation --id_offset 500)
python -u scripts/enrich_question_type.py --dataset $DS --split train \
  --in_dir $D/train_json_raw --out_dir $D/train_json --index_base 1 --id_offset 0
# NewsQA / TriviaQA
python -u scripts/enrich_question_type_llm.py --in_dir $D/train_json_raw --out_dir $D/train_json
```

**Bước 3. Embed thành `.pt`** cho từng phần:

```bash
python -u scripts/reembed_json_to_pt.py --json_dir $D/train_json --out_pt $D/train_pyg.pt \
  --embed 1 --model_name bert-base-uncased --pooling mean --max_length 256 --verify_n 3
```

**Bước 4. Sinh câu trả lời bằng vLLM, một backbone cho cả 4 dataset**, mỗi backbone ghi ra một file cache riêng. Trên Kaggle dùng [`notebooks/kaggle_step4_vllm.ipynb`](../notebooks/kaggle_step4_vllm.ipynb): gắn 4 Kaggle Dataset graph ở mục 7, sửa `BACKBONES`, *Save & Run All*; notebook tự tìm mọi dataset, ghi `cache/answers_<backbone>.jsonl` và `step4_report.md`, và chạy tiếp được khi gắn output của lần trước. Lệnh tương đương:

```bash
BB=BACKBONE::qwen2p5_7b_turbo
python -u scripts/precompute_cache_vllm.py \
  --pt_paths  data/hotpotqa/{train,val,test}_pyg.pt data/2wiki/{train,val,test}_pyg.pt \
              data/newsqa/{train,val,test}_pyg.pt  data/triviaqa/{train,val,test}_pyg.pt \
  --json_dirs data/hotpotqa/{train,val,test}_json  data/2wiki/{train,val,test}_json \
              data/newsqa/{train,val,test}_json    data/triviaqa/{train,val,test}_json \
  --agents_cfg prompts/roles.json --cache_path cache/answers_${BB##*::}.jsonl \
  --only_backbones $BB --tensor_parallel_size 2 \
  --temperature 0.2 --max_tokens 128 --max_tokens_oss 4096
```

Sau khi cả 4 backbone chạy xong, gộp các file cache rồi chép vào thư mục run của từng dataset. Trainer chỉ đọc cache nằm trong `--out_dir` và tìm theo khóa `qid_md5::agent_id`, nên các dòng thuộc dataset khác không gây lỗi:

```bash
mkdir -p $RUN && cat cache/answers_*.jsonl > $RUN/agent_answers_cache.jsonl
```

Kiểm tra mỗi dataset đủ 500 × 24 = 12.000 cặp (câu hỏi, agent), và tỷ lệ "No answer" của từng backbone dưới 25% (cell 15 trong notebook của PR #1).

**Bước 5. Train router** chỉ từ cache, không gọi LLM:

```bash
python -u scripts/train_router.py --dataset $DS --out_dir $RUN --resume "" \
  --pt_path $D/train_pyg.pt --json_dir $D/train_json \
  --val_pt_path $D/val_pyg.pt --val_json_dir $D/val_json \
  --test_pt_path $D/test_pyg.pt --test_json_dir $D/test_json \
  --epochs 20 --hid_dim 256 --layers 2 --lr 1e-4 --shuffle --device cuda \
  --use_llm 0 --eval_allow_llm 0 --topk_eval 24 --seed 0
```

Chạy 3 lần với `--seed 0`, `1`, `2`, mỗi lần một `--out_dir` riêng (ví dụ `${RUN}_s0`), và chép file cache vào từng thư mục. Cùng seed thì kết quả giống hệt nhau.

**Bước 6. Quét K từ 1 đến 24** với checkpoint tốt nhất. `--out_dir` phải giữ nguyên là `$RUN` để dùng lại cache; nếu để thư mục khác, mọi agent sẽ bị gán "unanswerable":

```bash
python -u scripts/train_router.py --eval_only --eval_split both --dataset $DS \
  --resume $RUN/router.ckpt.pt --out_dir $RUN --hid_dim 256 --layers 2 \
  --use_llm 0 --eval_allow_llm 0 ...  # các đường dẫn dữ liệu giống bước 5
```

Kết quả nằm trong `$RUN/eval_only_topk1_24_results.jsonl`, kèm EM/F1 của từng agent trên test.

**Cách nhanh: bước 5–6, baseline và ablation bằng một lệnh.** `scripts/run_router_experiments.py` gộp các file cache, tính 5 baseline và A1, train router chính cùng A2/A3/A4 với 3 seed, quét K = 1–24 (chọn K trên val, báo cáo test), rồi ghi `results.md` (trung bình ± độ lệch chuẩn) và `results.json`. Đã train rồi thì chạy lại chỉ tính lại bảng.

```bash
python scripts/run_router_experiments.py --dataset $DS --data_dir $D \
  --cache "cache/answers_*.jsonl" --out_root runs/$DS --device cuda
```

Phần quét K tính phân phối của router một lần cho mỗi câu rồi vote cho mọi K, nên nhanh hơn `--eval_only` mà cho đúng cùng con số (đã đối chiếu trên cùng checkpoint).

---

## 7. Thư mục và lưu trữ

```
data/<ds>/
  train_json_raw/  val_json_raw/  test_json_raw/   # bước 1
  train_json/      val_json/      test_json/       # bước 2 (có question type)
  train_pyg.pt     val_pyg.pt     test_pyg.pt      # bước 3
cache/
  answers_<backbone>.jsonl          # bước 4, một file cho mỗi backbone, tốn GPU nhất
runs/<ds>_router/
  agent_answers_cache.jsonl         # gộp từ cache/
  router.ckpt.pt  epoch_train_log.jsonl            # bước 5
  eval_only_topk1_24_results.jsonl                 # bước 6
  run_info.md                       # commit hash, GPU, lệnh đã chạy, khác biệt so với chuẩn
```

- `data/`, `cache/` và `runs/` không commit lên Git; chia sẻ qua Kaggle Dataset.

**Dữ liệu đã chia sẻ trên Kaggle** (gắn vào notebook qua *Add Input*, hoặc tải bằng `kaggle datasets download -d <slug> --unzip`):

| Dataset | Kaggle | Nội dung | Người upload |
| --- | --- | --- | --- |
| NewsQA | [namnguynnnn/agentrouter-newsqa-graphs](https://www.kaggle.com/datasets/namnguynnnn/agentrouter-newsqa-graphs) | Bước 1–3: `*_json_raw`, `*_json`, `*_pyg.pt`, `run_info.md` | Nam |
| HotpotQA | [namnguynnnn/agentrouter-hotpotqa-graphs](https://www.kaggle.com/datasets/namnguynnnn/agentrouter-hotpotqa-graphs) | Bước 1–3 (có question type), `run_info.md` | Nam |
| 2Wiki | [namnguynnnn/agentrouter-2wiki-graphs](https://www.kaggle.com/datasets/namnguynnnn/agentrouter-2wiki-graphs) | Bước 1–3 (có question type), `run_info.md` | Nam |
| TriviaQA | [namnguynnnn/agentrouter-triviaqa-graphs](https://www.kaggle.com/datasets/namnguynnnn/agentrouter-triviaqa-graphs) | Bước 1–3, `run_info.md` | Nam |
- Các file trong `cache/` không được xóa hay sửa tay.

---

## 8. Đánh giá và báo cáo

Mọi con số đưa vào bảng chung là EM/F1 trên test (100 câu), tính bằng `agentrouter_train/text_utils.py`, chạy 3 lần và ghi trung bình ± độ lệch chuẩn như paper.

1. **Checkpoint**: lấy epoch có F1 trên val cao nhất (code đã làm sẵn).
2. **K**: chọn trên **val** từ kết quả quét K = 1–24, rồi báo cáo test tại K đó và tại K = 24. Không chọn K bằng cách nhìn kết quả test.
3. **Baseline** tính từ cùng file cache, không gọi thêm LLM:
    - Average: trung bình EM/F1 của 24 agent.
    - Majority vote: vote không trọng số trên 24 câu trả lời.
    - Best LLM: backbone có F1 trung bình cao nhất trên val.
    - Best agent: agent có F1 cao nhất trên val, báo cáo điểm của nó trên test.
    - Oracle: agent tốt nhất cho từng câu (cận trên).
    Lệnh:

    ```bash
    python scripts/compute_baselines.py --val_pt_path $D/val_pyg.pt --test_pt_path $D/test_pyg.pt \
      --cache_path $RUN/agent_answers_cache.jsonl --out_json $RUN/baselines.json
    ```

4. **3 lần chạy** dùng chung một cache, chỉ khác `--seed` của router. Router train vài phút trên CPU nên gần như không tốn tài nguyên.
5. LLM-Blender, HybridLLM, GraphRouter: chưa làm trong đợt này.

**Bảng kết quả chung (F1 / EM trên test)**

| Phương pháp | HotpotQA | 2Wiki | NewsQA | TriviaQA |
| --- | --- | --- | --- | --- |
| Average |  |  |  |  |
| Majority vote |  |  |  |  |
| Best LLM |  |  |  |  |
| Best agent |  |  |  |  |
| AgentRouter, K chọn trên val |  |  |  |  |
| AgentRouter, K = 24 |  |  |  |  |
| Oracle |  |  |  |  |

**Việc cần làm trước bước 5**
- [x] Thêm `--seed` vào `scripts/train_router.py` (PR #3).
- [x] Viết script tính 5 baseline: `scripts/compute_baselines.py` (PR #3).

---

## 9. Ablation chung

Cả 4 ablation dùng lại cache của bước 4 nên không tốn thêm GPU. Chúng trả lời câu hỏi mà paper chưa kiểm tra: knowledge graph có thực sự giúp router không.

| ID | Thay đổi so với cấu hình chuẩn | Câu hỏi trả lời | Cách chạy |
| --- | --- | --- | --- |
| A1 | Trọng số agent cố định cho mọi câu: softmax(F1 trung bình trên train / τ) | Mức cải thiện có chỉ đến từ prior chung của dataset không? | `scripts/ablation_fixed_prior.py` (không train) |
| A2 | Router không có message passing: chỉ embedding câu hỏi và agent | Graph có hơn một router thường không? | `train_router.py --layers 0` |
| A3 | Bỏ cạnh agent→entity | Cạnh agent→entity có ích không? | `train_router.py --drop_edges manages managed_by` |
| A4 | Nhãn one-hot vào agent tốt nhất (cross-entropy) thay cho nhãn mềm (KL) | Nhãn mềm có cần không? | `train_router.py --loss ce` |

A2–A4 dùng đúng lệnh bước 5, chỉ thêm tham số trong bảng, cũng chạy 3 seed và quét K như bước 6. Mỗi ablation dùng một `--out_dir` riêng (ví dụ `runs/${DS}_A3_s0`), chép file cache vào đó. A1:

```bash
python scripts/ablation_fixed_prior.py --train_pt_path $D/train_pyg.pt --val_pt_path $D/val_pyg.pt \
  --test_pt_path $D/test_pyg.pt --cache_path $RUN/agent_answers_cache.jsonl --out_json $RUN/ablation_a1.json
```

---

## 10. Ghi chú theo dataset

| Dataset | Question type (bước 2) | Điểm cần chú ý |
| --- | --- | --- |
| HotpotQA | `enrich_question_type.py --dataset hotpotqa`; 2 type: comparison, bridge | **Đã xong bước 1–3** (17 phút local). Context trung vị ~5.500 ký tự; đáp án gold còn trong context sau khi cắt: 74–79% (cận dưới, vì đáp án yes/no không có trong context). Kết quả PR #2 giữ làm thí nghiệm phụ |
| 2Wiki | `enrich_question_type.py --dataset 2wiki`; 4 type trong `prompts/2wiki.json` | **Đã xong bước 1–3** (12 phút local). Context trung vị ~3.400 ký tự; đáp án gold còn trong context sau khi cắt: 83–86% (cận dưới) |
| NewsQA | `enrich_question_type_llm.py`; 8 type trong `prompts/newsqa.json` | **Đã xong bước 1–3** (Nam): 300 / 100 / 100, lấy theo số câu có đáp án (mục 2). Context trong bản HF này ngắn (khoảng 1.200 ký tự), nên 94–100% đáp án gold còn trong context sau khi cắt. Khoảng 5 câu hỏi liên tiếp dùng chung một bài báo. Chưa gắn question type |
| TriviaQA | `enrich_question_type_llm.py`; 8 type trong `prompts/triviaqa.json` | **Đã xong bước 1–3** (73 phút local), chưa gắn question type. Context là cả trang Wikipedia (trung vị ~26.000 ký tự). 61/16/26 câu train/val/test không có wiki context (agent trả lời bằng kiến thức có sẵn). Đáp án gold có trong context đầy đủ 64–76%, nhưng chỉ còn **43–57%** sau khi cắt 3500 ký tự: giới hạn của code gốc, giữ nguyên |

---

## 11. Khác paper (ghi kèm mọi bảng kết quả)

| Mục | Paper | Nhóm |
| --- | --- | --- |
| Số mẫu train | 500 | 300 |
| Cách lấy mẫu NewsQA | Slice cố định, test = `validation[100:200]` | 300 / 100 / 100 câu có đáp án đầu tiên; test = dòng 149–283 |
| Question type NewsQA, TriviaQA | Không nói rõ (Phụ lục B.3: quét từ khóa câu hỏi) | Chưa gắn (cần `OPENAI_API_KEY`); model dùng `type_proj` từ câu hỏi |
| Cạnh agent→entity | Agent tự chọn entity bằng LLM | Heuristic (`--use_llm 0`) |
| Cách gọi backbone | API Together | vLLM local trên Kaggle 2× T4, fp16 |
| Qwen / Llama | Bản Turbo / Lite | Bản Instruct gốc |
| Mixtral | Bản đầy đủ | 4-bit, hoặc thay bằng Mistral-7B nếu không chạy được |
| gpt-oss-20b | Có | Có, hoặc thay thế nếu không chạy được trên T4 |

---

## 12. Git, PR và checklist nộp kết quả

PR #1, #2, #3 đã merge vào `main` (2026-12-09). Mọi người `git pull origin main` rồi làm trên nhánh riêng tách từ `main`.

- Nhánh: `feat/<ds>-<việc>` cho thay đổi riêng một dataset, `fix/<việc>` cho sửa code dùng chung.
- Sửa code dùng chung (`graph_build/`, `agentrouter_train/`, `scripts/`) phải là PR riêng và có ít nhất một người khác review.
- Không commit `data/`, `cache/`, `runs/`, `.env`, file `.pyc` hay API key.
- PR kết quả gồm `run_info.md` và các con số điền vào bảng chung.

**Checklist trước khi nộp kết quả một dataset**
- [ ] Chạy trên commit `main` đã ghi trong `run_info.md`, không có thay đổi chưa commit.
- [ ] Số mẫu: 300 / 100 / 100 (NewsQA lấy theo số câu có đáp án, xem mục 2).
- [ ] Graph dựng với `--use_llm 0`; node question được embed từ nội dung câu hỏi.
- [ ] Cache đủ 12.000 cặp, temperature 0.2, tỷ lệ "No answer" từng backbone dưới 25%.
- [ ] Train với `--use_llm 0 --eval_allow_llm 0`; không có agent nào bị gán "unanswerable".
- [ ] K chọn trên val; test báo cáo tại K đó và tại K = 24.
- [ ] 3 lần chạy với 3 seed, ghi trung bình ± độ lệch chuẩn.
- [ ] Đủ 5 baseline, tính từ cùng cache.
- [ ] Mọi khác biệt so với cấu hình chuẩn được ghi trong `run_info.md` và bảng "Khác paper".

---

## 13. Việc còn mở

- [ ] Số tài khoản Kaggle đã xác minh số điện thoại (quyết định cách chia backbone ở mục 1).
- [ ] Kết quả chạy thử (mục 5): chốt model thay thế cho Mixtral và gpt-oss nếu cần.
- [x] Sửa `precompute_cache_vllm.py`: dùng fp16 trên T4 (PR #3; chọn tự động, ép tay bằng `--dtype`).
- [x] Merge PR #1, #2, #3 vào `main` (2026-12-09).
- [x] Huy: đã sửa trong PR #1 trước khi merge — `max_tokens_oss` mặc định 4096 và in số output bị cắt, tự ép `max_workers=1` khi spaCy chạy GPU, temperature mặc định 0.2.
- [ ] Long: PR #2 đã đưa `CLAUDE.md` và `.claude/skills/kaggle-run/` vào repo; xem lại nội dung cho phù hợp với cả nhóm.
- [x] Người phụ trách TriviaQA: Denver.
- [x] Notebook Kaggle chung: `notebooks/kaggle_pilot_vllm.ipynb` (chạy thử) và `notebooks/kaggle_step4_vllm.ipynb` (bước 4, chưa chạy thật).
