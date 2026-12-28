# Chạy pipeline trên Google Colab (Pro) / Kaggle

## Những gì đã được chuẩn bị sẵn trong code cho 2 môi trường này

- `device="auto"` trong `model_wrappers.py` — transformers tự chọn GPU/offload,
  không cần biết trước Colab cấp T4/L4/A100.
- `quantization: 4bit` (bitsandbytes NF4) — bắt buộc nếu rơi vào T4 (16GB VRAM);
  nếu Colab Pro cấp A100/L4 (VRAM lớn), có thể bỏ để chạy bf16 đầy đủ, chất
  lượng cao hơn một chút.
- `batch_size` trong config — tận dụng GPU thay vì chạy tuần tự từng câu.
  Với T4: batch_size=4 an toàn. Với A100/L4 (Colab Pro): thử 8-16.
- **Resume tự động**: `run_pilot.py` đọc file kết quả cũ (nếu có), bỏ qua các
  câu đã chạy, chỉ chạy tiếp phần còn thiếu — quan trọng vì Colab free/Pro đều
  có giới hạn thời gian phiên và có thể ngắt giữa chừng.
- Flag `--model_name` — chạy từng model một lần runtime thay vì load nhiều
  model 7B cùng lúc trong 1 phiên (tránh OOM, và nếu phiên ngắt giữa chừng chỉ
  mất tiến độ của 1 model, không phải toàn bộ).

## Checklist trước khi chạy

1. **Bật GPU**: Colab → Runtime → Change runtime type → GPU (A100/L4 nếu Colab
   Pro cho chọn). Kaggle → Settings → Accelerator → GPU, và **Settings → Internet: On**
   (bắt buộc để `pip install` và tải model từ HuggingFace).
2. **Mount Google Drive** (Colab) hoặc dùng `/kaggle/working/` (Kaggle) để
   `results/` không mất khi hết phiên:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   # trỏ RESULTS_DIR trong run_pilot.py / evaluate.py ra thư mục trong Drive,
   # hoặc đơn giản hơn: chạy toàn bộ project trong /content/drive/MyDrive/...
   ```
3. **HF token** (nếu model gated, ví dụ cần accept license trước khi tải):
   ```python
   import os
   os.environ["HF_TOKEN"] = "hf_xxx..."
   ```
4. **API key** cho model qua API (OpenAI/OpenRouter):
   ```python
   import os
   os.environ["OPENAI_API_KEY"] = "sk-..."
   os.environ["OPENROUTER_API_KEY"] = "sk-or-..."
   ```

## Lệnh chạy mẫu (1 cell Colab/Kaggle)

```bash
!pip install -q -r requirements.txt

# Chạy model local (vd: Vistral) trên GPU Colab — 1 model/lần
!python run_pilot.py --dataset vm14k --strategy zeroshot \
    --sample_per_level 100 --model_name vistral-7b-chat

!python run_pilot.py --dataset vm14k --strategy cot \
    --sample_per_level 100 --model_name vistral-7b-chat

# Model qua API không cần GPU — có thể chạy cùng lúc, không cần --model_name
!python run_pilot.py --dataset vm14k --strategy zeroshot --sample_per_level 100

# Sau khi đủ các lần chạy cần thiết
!python evaluate.py
```

## Lưu ý thêm

- **Colab Pro vs free**: khác biệt chính là loại GPU cấp (A100/L4 thay vì T4)
  và thời gian phiên dài hơn — code không cần biết trước đang chạy trên loại
  nào nhờ `device="auto"`, chỉ cần bạn chỉnh `quantization`/`batch_size` trong
  YAML cho phù hợp sau khi biết GPU thực tế được cấp (`!nvidia-smi` để kiểm tra).
- **Kaggie giới hạn GPU quota** (thường ~30h/tuần) — nên ưu tiên chạy các model
  local trước, để dành model API (không tốn quota GPU) chạy sau hoặc chạy ở
  môi trường khác (máy cá nhân/Colab) nếu gần hết quota.
- Nếu Colab ngắt kết nối giữa chừng: chỉ cần chạy lại ĐÚNG lệnh cũ — cơ chế
  resume sẽ tự bỏ qua phần đã xong.
- Chạy `evaluate.py` sau khi tải `results/` về máy cá nhân cũng được — không
  bắt buộc chạy trên Colab/Kaggle vì bước này không cần GPU.

## Dựng Kho Tri Thức RAG 3 Nguồn (BYT + Dược thư QGVN + ViMedAQA train)

Kho tri thức 3 nguồn hợp nhất Phác đồ/Quy trình BYT (`1.426` tài liệu), Dược thư Quốc gia Việt Nam 2018 (`700` tài liệu) và trường `context` (tuyệt đối không nạp `question`/`answer`) từ tập `train` của `tmnam20/ViMedAQA` (`1.935` bài viết / `17.485` đoạn sau lọc boilerplate & khử trùng lặp 2 tầng `word 3-gram Jaccard >= 0.92`).

> **Lưu ý chống Data Leakage:** Kho KB tích hợp `ViMedAQA (train)` **chỉ** dùng để đánh giá trên **VM14K** (0% leakage) và vận hành **Web CAMEC**. **Không** dùng kho KB này để đánh giá RAG trên tập `test` của chính `ViMedAQA` vì bộ dữ liệu đó chia train/val/test ngẫu nhiên theo dòng QA (91,7% `context` và 100% `article_url` trùng với `train`).

1. **Tiền xử lý nguồn `ViMedAQA (config="all", split="train")`** (sinh `data/vimedaqa_unified.jsonl` và `data/vimedaqa_prep_report.json`):
   ```bash
   # Trên Colab/Kaggle (đã có datasets/pyarrow/pandas):
   python scripts/prepare_vimedaqa_kb.py \
       --dataset-id tmnam20/ViMedAQA \
       --config all \
       --split train \
       --parquet-filename all/train-00000-of-00001.parquet \
       --output data/vimedaqa_unified.jsonl \
       --report data/vimedaqa_prep_report.json \
       --min-words 10 \
       --near-dup-threshold 0.92

   # Trên máy local thiếu pyarrow/datasets (dùng uv):
   uv run --no-project --with pyarrow --with pandas --with huggingface_hub \
       python scripts/prepare_vimedaqa_kb.py
   ```
   *(Có thể thêm `--dry-run` để kiểm tra thống kê mà không ghi tệp.)*

2. **Chunking Parent-Child hợp nhất 3 nguồn** (mặc định tự nạp `data/vimedaqa_unified.jsonl` nếu tồn tại):
   ```bash
   python -m chunking.build_kb \
       --guidelines data/clinical_guidelines_unified.jsonl \
       --drugs data/drug_monographs_unified.jsonl \
       --vimedaqa data/vimedaqa_unified.jsonl \
       --out-dir data/kb \
       --workers 4
   ```

   **Rollback / Ablation về KB gốc 2 nguồn (bỏ ViMedAQA):**
   ```bash
   python -m chunking.build_kb --no-vimedaqa --out-dir data/kb --workers 4
   ```

3. **Tái dựng chỉ mục Dense (FAISS) và Sparse (BM25)** (chạy lại cả hai sau mỗi lần đổi KB để đồng nhất 100% `child_ids.json`):
   ```bash
   python -m rag.build_index --kb-dir data/kb --index-dir data/kb/index
   python -m rag.build_bm25 --kb-dir data/kb --index-dir data/kb/index
   ```

## Chạy Ablation Hybrid RAG + Rerank + Cutoff (VM14K)

1. **Dựng chỉ mục BM25** (chỉ 1 lần, cùng với dense index trong `data/kb/index`):
   ```bash
   python -m rag.build_bm25 --kb-dir data/kb --index-dir data/kb/index
   ```

2. **Khuyến nghị tránh OOM trên Colab T4 (15 GB VRAM):**
   - Đặt biến môi trường trước khi chạy:
     ```bash
     export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
     ```
   - Giữ `max_tokens: 32` cho VM14K MCQ trong `configs/models.yaml` và luôn truyền `--model_name <tên_model>`.
   - `hybrid_rag` tự động chạy 2 pha: Pha 1 truy xuất + rerank và ghi cache `.retrieval.jsonl`, giải phóng VRAM hoàn toàn (`unload()` + `empty_cache()`), rồi Pha 2 mới nạp LLM. Nếu cần an toàn tuyệt đối có thể thêm `--rerank_device cpu`.

3. **5 run ablation (cùng `--vm14k_path test/data-processed-shuffled0.jsonl`):**
   ```bash
   # 1. Dense + Rerank
   python run_pilot.py --dataset vm14k --strategy hybrid_rag --retrieval_mode dense \
       --rerank --run_tag dense_rr --vm14k_path test/data-processed-shuffled0.jsonl \
       --sample_per_level 2000 --model_name gemma3-12b

   # 2. BM25 thuần
   python run_pilot.py --dataset vm14k --strategy hybrid_rag --retrieval_mode bm25 \
       --no-rerank --run_tag bm25 --vm14k_path test/data-processed-shuffled0.jsonl \
       --sample_per_level 2000 --model_name gemma3-12b

   # 3. Hybrid RRF (không rerank)
   python run_pilot.py --dataset vm14k --strategy hybrid_rag --retrieval_mode hybrid \
       --no-rerank --run_tag hybrid --vm14k_path test/data-processed-shuffled0.jsonl \
       --sample_per_level 2000 --model_name gemma3-12b

   # 4. Hybrid + Rerank (không cutoff -> thu top_rerank_score để quét ngưỡng)
   python run_pilot.py --dataset vm14k --strategy hybrid_rag --retrieval_mode hybrid \
       --rerank --run_tag hybrid_rr --vm14k_path test/data-processed-shuffled0.jsonl \
       --sample_per_level 2000 --model_name gemma3-12b

   # Quét ngưỡng offline (không cần chạy lại LLM) để tìm t*
   python evaluate.py --results_dir results --cutoff_sweep \
       --sweep_hybrid results/vm14k_hybrid_rag-hybrid_rr_gemma3-12b.jsonl \
       --sweep_zeroshot results/vm14k_zeroshot_gemma3-12b.jsonl \
       --dev_ratio 0.2 --seed 42

   # 5. Hybrid + Rerank + Cutoff t* (tái sử dụng cache từ run 4, chỉ chạy Pha 2 sinh LLM)
   python run_pilot.py --dataset vm14k --strategy hybrid_rag --retrieval_mode hybrid \
       --rerank --rag_score_threshold <t*> --run_tag hybrid_rr_t \
       --retrieval_cache results/vm14k_hybrid_rag-hybrid_rr_gemma3-12b.retrieval.jsonl \
       --vm14k_path test/data-processed-shuffled0.jsonl \
       --sample_per_level 2000 --model_name gemma3-12b
   ```

## Chạy Web Multi-Agent (CAMEC) + Cloudflare Tunnel trên Google Colab (T4 15 GB)

```bash
# 1. Cài thêm các gói Web/Async nhẹ
!pip install -q -r requirements-web.txt

# 2. (Tùy chọn) Tải cloudflared để mở link HTTPS công khai
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared
!chmod +x /usr/local/bin/cloudflared

# 3. Thiết lập biến môi trường (profile colab_t4 bật GPU cho cả Encoder + Reranker)
import os
os.environ["MAS_PROFILE"] = "colab_t4"
os.environ["MAS_ROUTER_MODE"] = "api"   # Đổi thành "local" nếu đã chạy llama-server ở cổng 8081
os.environ["MAS_API_BASE_URL"] = "https://api.openai.com/v1"
os.environ["OPENAI_API_KEY"] = "sk-..."
os.environ["MAS_EXPERT_MODEL"] = "gpt-4o-mini"
os.environ["MAS_JUDGE_MODEL"] = "gpt-4o"

# 4. (Tùy chọn) Nếu muốn chạy Quyet-1.0-Medium GGUF local trên Colab GPU:
# !huggingface-cli download mradermacher/Quyet-1.0-Medium-GGUF Quyet-1.0-Medium.Q4_K_M.gguf --local-dir /content/models/quyet
# !./llama-server -m /content/models/quyet/Quyet-1.0-Medium.Q4_K_M.gguf --host 127.0.0.1 --port 8081 --ctx-size 2048 --n-gpu-layers -1 &

# 5. Khởi chạy FastAPI ở background + mở Cloudflare Quick Tunnel
!nohup uvicorn app.main:app --host 0.0.0.0 --port 8000 > /tmp/mas_web.log 2>&1 &
!sleep 5 && cloudflared tunnel --url http://127.0.0.1:8000
```

## Thực nghiệm đối sánh 5 hệ thống trên toàn tập Test VM14K (5.566 câu) — Google Colab L4 24GB

Quy trình tách **4 pha tuần tự** để không bao giờ nạp chồng 2 mô hình lớn lên 24 GB VRAM, lưu thẳng kết quả vào Google Drive để resume an toàn khi ngắt phiên.

### Chuẩn bị môi trường & Google Drive

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OUT_DIR="/content/drive/MyDrive/camec_5way_results"
mkdir -p "$OUT_DIR"
```

*(Trong Python cell trước đó: `from google.colab import drive; drive.mount('/content/drive')`.)*

### Pha 1 — Chạy Router (`Quyet-1.2-Small` hoặc `Quyet-1.0-Medium`)

```bash
pip install -q "quyet[student]>=1.2.0"

# Cách 1: chinhnc/Quyet-1.2-Small (mặc định, prompt độ phức tạp)
python scripts/run_router_quyet.py \
    --preset quyet-1.2-small \
    --vm14k_path test/splits/shuffled0/test.jsonl \
    --sample_per_level 0 \
    --results_dir "$OUT_DIR" \
    --batch_size 16

# Cách 2: chinhnc/Quyet-1.0-Medium (cùng họ Qwen3.5, prompt riêng kết hợp độ phức tạp + đủ kiến thức)
python scripts/run_router_quyet.py \
    --preset quyet-1.0-med \
    --vm14k_path test/splits/shuffled0/test.jsonl \
    --sample_per_level 0 \
    --results_dir "$OUT_DIR" \
    --batch_size 16
```

- Đầu ra: `$OUT_DIR/vm14k_router_quyet1.2-small.jsonl` hoặc `$OUT_DIR/vm14k_router_quyet1.0-medium.jsonl` (tự resume nếu chạy lại; tự bỏ qua dòng `[ERROR]`; giải phóng sạch VRAM khi kết thúc). Có thể ghi đè prompt bằng `--prompt_mode complexity | quyet1_0_med_knowledge | auto`.

### Pha 2 & 3 — Chạy 3 chiến lược cơ sở trên `Qwen/Qwen3.5-9B`

Dùng `--sample_per_level 0` để giữ nguyên 100% 5.566 câu theo thứ tự gốc, `--no-enable_thinking` để chạy Non-Thinking mode ở `temperature=0.0`.

#### Lựa chọn A — `local_hf` (mặc định ổn định trên L4 24GB)

```bash
# 1) 0-shot
python run_pilot.py \
    --dataset vm14k --strategy zeroshot \
    --vm14k_path test/splits/shuffled0/test.jsonl \
    --sample_per_level 0 \
    --model_name qwen3.5-9b \
    --backend local_hf \
    --batch_size 4 --max_tokens 32 \
    --no-enable_thinking \
    --results_dir "$OUT_DIR"

# 2) Hybrid RAG + Rerank (không cutoff -> xuất kèm .retrieval.jsonl có retrieval_latency_sec)
python run_pilot.py \
    --dataset vm14k --strategy hybrid_rag \
    --retrieval_mode hybrid --rerank --run_tag nocut \
    --vm14k_path test/splits/shuffled0/test.jsonl \
    --sample_per_level 0 \
    --model_name qwen3.5-9b \
    --backend local_hf \
    --batch_size 2 --max_tokens 32 \
    --no-enable_thinking \
    --results_dir "$OUT_DIR"

# 3) CoT
python run_pilot.py \
    --dataset vm14k --strategy cot \
    --vm14k_path test/splits/shuffled0/test.jsonl \
    --sample_per_level 0 \
    --model_name qwen3.5-9b \
    --backend local_hf \
    --batch_size 4 --max_tokens 1024 \
    --no-enable_thinking \
    --results_dir "$OUT_DIR"
```

#### Lựa chọn B — Tăng tốc với `vllm` offline (tùy chọn)

> Lưu ý: nếu `vllm` xung đột wheel PyTorch/CUDA trên phiên Colab hiện tại, chỉ cần quay về Lựa chọn A (`--backend local_hf`) mà không phải đổi dữ liệu hay cache.

```bash
pip install -q vllm

# 1) 0-shot
python run_pilot.py \
    --dataset vm14k --strategy zeroshot \
    --vm14k_path test/splits/shuffled0/test.jsonl \
    --sample_per_level 0 \
    --model_name qwen3.5-9b \
    --backend vllm \
    --batch_size 64 --max_tokens 32 \
    --no-enable_thinking \
    --results_dir "$OUT_DIR"

# 2) Hybrid RAG + Rerank (không cutoff)
python run_pilot.py \
    --dataset vm14k --strategy hybrid_rag \
    --retrieval_mode hybrid --rerank --run_tag nocut \
    --vm14k_path test/splits/shuffled0/test.jsonl \
    --sample_per_level 0 \
    --model_name qwen3.5-9b \
    --backend vllm \
    --batch_size 64 --max_tokens 32 \
    --no-enable_thinking \
    --results_dir "$OUT_DIR"

# 3) CoT
python run_pilot.py \
    --dataset vm14k --strategy cot \
    --vm14k_path test/splits/shuffled0/test.jsonl \
    --sample_per_level 0 \
    --model_name qwen3.5-9b \
    --backend vllm \
    --batch_size 64 --max_tokens 1024 \
    --no-enable_thinking \
    --results_dir "$OUT_DIR"
```

### Pha 4 — Hợp thành tất định 2 Pipeline & Xuất báo cáo đối sánh 5 hệ thống (chạy trên CPU)

```bash
python scripts/evaluate_5way.py \
    --router_jsonl "$OUT_DIR/vm14k_router_quyet1.0-medium.jsonl" \
    --zeroshot_jsonl "$OUT_DIR/vm14k_zeroshot_qwen3.5-9b.jsonl" \
    --cot_jsonl "$OUT_DIR/vm14k_cot_qwen3.5-9b.jsonl" \
    --rag_jsonl "$OUT_DIR/vm14k_hybrid_rag-nocut_qwen3.5-9b.jsonl" \
    --retrieval_cache "$OUT_DIR/vm14k_hybrid_rag-nocut_qwen3.5-9b.retrieval.jsonl" \
    --manifest_json test/splits/split_manifest.json \
    --router_escalate_threshold 0.35 \
    --rag_score_threshold 0.6 \
    --output_dir "$OUT_DIR/eval_5way_r035_t060"
```

- `--router_escalate_threshold 0.35` là ngưỡng định tuyến chung đã hiệu chuẩn trên tập `val` cho `Quyet-1.0-Medium` (`1 - P(LOW) >= 0.35` áp dụng đồng bộ cho cả `P1` và `P2`; bỏ trống cờ này nếu muốn quay về quy tắc `argmax MEDIUM/HIGH` mặc định).
- Có thể đổi `--rag_score_threshold` (ví dụ `0.25`, `0.35`, `0.60`) và `--output_dir` để tái hợp thành `P2` (`router_rag`) cùng toàn bộ 16 tệp CSV/JSONL/`report_5way.md` chỉ trong vài giây trên CPU mà không cần chạy lại GPU.

#### Thử nghiệm suy luận ngắn cho RAG (`--rag_reasoning`, tái sử dụng `.retrieval.jsonl` cũ)

Không cần chạy lại bước Retrieve + Rerank — chỉ cần trỏ `--retrieval_cache` vào file `.retrieval.jsonl` sẵn có (chế độ `--rag_query_mode question`):

```bash
python run_pilot.py \
    --dataset vm14k --strategy hybrid_rag \
    --retrieval_mode hybrid --rerank \
    --rag_query_mode question \
    --rag_reasoning \
    --run_tag rag_reason \
    --retrieval_cache "$OUT_DIR/vm14k_hybrid_rag-nocut_qwen3.5-9b.retrieval.jsonl" \
    --vm14k_path test/splits/shuffled0/val.jsonl \
    --sample_per_level 0 \
    --model_name qwen3.5-9b \
    --backend vllm \
    --batch_size 64 --max_tokens 320 \
    --no-enable_thinking \
    --results_dir "$OUT_DIR"
```

*(Đổi `--backend local_hf --batch_size 4` nếu không dùng `vllm`; có thể thêm `--rag_score_threshold 0.6` để cắt luôn chunk #2/#3 điểm thấp khỏi prompt.)*
