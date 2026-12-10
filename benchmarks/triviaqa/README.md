# Benchmark AgentRouter trên TriviaQA

Lượt đánh giá `20261210T133721298216Z` dùng RouterGNN tại commit
`13fc07f5b260d25a2b6b6d232f5b693c3c1dfb61`. Kết quả theo
[quy trình chung của nhóm](../../docs/QUY_TRINH_CHUNG.md) trên Kaggle với hai GPU T4.

## Kết quả trên tập test

| Phương pháp | F1 (%) | EM (%) |
| --- | ---: | ---: |
| Majority Vote | 53.14 | 42.00 |
| AgentRouter, K chọn trên validation | **54.91 ± 1.91** | **43.67 ± 1.53** |
| AgentRouter, K = 24 | 54.81 ± 1.05 | 44.00 ± 0.00 |

Các hàng AgentRouter báo cáo trung bình ± độ lệch chuẩn mẫu qua seed 42, 43 và
44. Cả ba seed dùng cùng một cache câu trả lời. Mỗi baseline được tính một lần
trên cache đó. K được chọn riêng theo F1 trên validation, lần lượt là 3, 14 và 18.
Các chỉ số được lấy từ [final_results.csv](results/final_results.csv) và
[seed_metrics.csv](results/seed_metrics.csv).

Kết quả ứng với thiết lập tái lập rút gọn. Lượt chạy dùng 300 mẫu train, cạnh
agent–entity dựng bằng heuristic và bốn checkpoint chạy bằng vLLM 0.11.2.
So sánh cùng K = 24 với [Bảng 2 của bài báo](https://aclanthology.org/2026.acl-long.33.pdf#page=6),
lượt chạy thấp hơn 8.55 điểm phần trăm F1 và 7.00 điểm phần trăm EM.
[paper_comparison.csv](results/paper_comparison.csv)

## Dữ liệu và cấu hình

- `mandarjoshi/trivia_qa`, cấu hình `rc`, revision
  `0f7faf33a3908546c6fd5b73a660e0f8ff173c2f`.
- Train dùng `train[0:300]`, validation dùng `validation[0:100]` và test dùng
  `validation[100:200]`.
- 24 agent gồm bốn backbone với sáu chiến lược mỗi backbone. Cache có 12.000
  cặp câu hỏi–agent đã xác minh.
- Checkpoint thực tế gồm Qwen2.5-7B-Instruct, NousResearch Meta-Llama-3-8B-Instruct,
  Falcon3-7B-Instruct và Mistral-7B-Instruct-v0.3. Mistral chạy FP16.
- Cấu hình yêu cầu có `weight_decay` và `gradient_clip`. Lượt chạy chưa xác minh
  hai tham số này qua giao diện của trainer.

[Cấu hình thí nghiệm](results/experiment_config.json) ·
[Phiên bản model và SHA-256 cache](results/cache_validation_summary.json) ·
[Thông tin lượt chạy](results/run_info.md) ·
[Kiểm tra tham số](results/hyperparameter_audit.json)

## Tệp trong gói

| Tệp | Nội dung |
| --- | --- |
| [final_results.csv](results/final_results.csv) | Bảng tổng hợp F1 và EM |
| [seed_metrics.csv](results/seed_metrics.csv), [frozen_selection.json](results/frozen_selection.json) | Checkpoint, K và điểm cho từng seed |
| [topk_metrics.csv](results/topk_metrics.csv), [topk_aggregate.csv](results/topk_aggregate.csv) | Kết quả từng K và kết quả tổng hợp |
| [agent_metrics.csv](results/agent_metrics.csv), [training_metrics.csv](results/training_metrics.csv) | Điểm theo agent và theo epoch |
| [reproduce_kaggle.ipynb](reproduce_kaggle.ipynb) | Các bước dựng graph, sinh cache và đánh giá RouterGNN |
| [triviaqa_statistics.py](triviaqa_statistics.py), [charts/](charts/) | Script đọc CSV và hai biểu đồ đã xuất |

## Chạy lại và vẽ biểu đồ

Nhập [reproduce_kaggle.ipynb](reproduce_kaggle.ipynb) vào Kaggle, chọn **GPU T4 ×2**,
bật **Internet**, rồi dùng **Save & Run All** để lưu Output. Notebook ghim commit
đã dùng và tạo hai archive trong Output sau khi dựng graph và sinh cache.
Lượt tạo cache gốc có tại [Kaggle Cache Builder, Version 1](https://www.kaggle.com/code/dngminhhunhkhi/agentrouter-triviaqa-cache-builder/output?scriptVersionId=380748782).

Từ thư mục gốc của repo, chạy lệnh sau với Python 3.10+ và Matplotlib:

```bash
python3 benchmarks/triviaqa/triviaqa_statistics.py \
  benchmarks/triviaqa/results/final_results.csv \
  --output-dir benchmarks/triviaqa/charts
```
