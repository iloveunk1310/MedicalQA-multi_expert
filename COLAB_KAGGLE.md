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

## Ablation Kho Tri Thức KL2026 trên VM14K (A1–A6)

Script `scripts/assemble_kl2026_kb.py` tái sử dụng trực tiếp các vector `float32[N, 768]` `IndexFlatIP` (`IxFI`) của kho hiện tại (`data/kb`) và kho khóa trước (`2026_KL_CTTT3_08/src/data/indices`) **thuần trên CPU (0 giây GPU, ~2–3 phút)**, xuất ra thư mục riêng mà không đụng tới `data/kb/`.

### Bảng đối chiếu 6 biến thể KB (`A1`–`A6`)

| Mã | Tên biến thể | Nguồn thành phần | Docs | Parents | Children | FAISS (`float32`) | Thư mục / Tổng dung lượng | RAM runtime ước tính |
|---|---|---|---:|---:|---:|---:|---|---:|
| **A1** | KB gốc 2 nguồn chuẩn | `byt,duocthu` | `2.126` | `16.456` | `30.674` | `89,87 MB` | `data/kb_a1_byt_dt` (~200 MB) | ~0,5 GB |
| **A2** | KB hiện tại 3 nguồn | `byt,duocthu,vimedaqa` (`data/kb`) | `4.061` | `33.984` | `49.530` | `145,11 MB` | `data/kb` (sẵn có) | ~0,8 GB |
| **A3** | KL2026 Lâm sàng | `vinmec,drug_monograph` (bỏ 53k biệt dược) | `60.512` | `112.913` | `253.096` | `741,49 MB` | `data/kb_kl2026_clinical` (**1.764,47 MB**)* | ~2,3 GB |
| **A4** | KL2026 Đầy đủ | `vinmec,drug_monograph,drug_product` | `114.384` | `169.518` | `320.417` | `938,72 MB` | `data/kb_kl2026_full` (~2,2 GB) | ~2,8 GB |
| **A5** | **Hợp nhất Lâm sàng (khuyến nghị chính)** | `byt,duocthu,vimedaqa` + `vinmec,drug_monograph` | `64.573` | `146.897` | `302.626` | `886,60 MB` | `data/kb_unified_clinical` (**2.044,13 MB**)* | ~2,6 GB |
| **A6** | Hợp nhất Toàn phần | Đủ 6 nguồn (`base all` + `kl2026 all`) | `118.445` | `203.502` | `369.947` | `1.083,83 MB` | `data/kb_unified_full` (~2,5 GB) | ~3,0 GB |

*\*Số liệu dung lượng thực tế đã dựng trên đĩa (`kb_children.jsonl` ở dạng compact `children_compact=true`: ~68,8 MB cho A3 và ~83,1 MB cho A5). Các bản có nguồn KL2026 tự động đồng bộ **37 từ dừng** của KL2026 (`--bm25-stopwords auto`) giữa chỉ mục BM25 và truy vấn thông qua `bm25_manifest.json`.*

### Bước 1 — Dựng từng biến thể KB trên CPU

Đặt đường dẫn kho chỉ mục khóa trước:

```bash
export KL_DIR="d:/tai_lieu_hoc (1)/thesis/KL_2026_CTTT3_08_MaNguon/2026_KL_CTTT3_08/src/data/indices"
# (Có thể thêm --dry-run vào bất kỳ lệnh nào bên dưới để kiểm tra thống kê trước khi ghi tệp)

# A1 — KB gốc 2 nguồn chuẩn (byt, duocthu)
python scripts/assemble_kl2026_kb.py \
    --mode base --base-kb-dir data/kb --base-sources byt,duocthu \
    --out-dir data/kb_a1_byt_dt

# A2 — KB hiện tại 3 nguồn (dùng trực tiếp data/kb, không cần dựng lại)

# A3 — KL2026 Lâm sàng (vinmec, drug_monograph; bỏ drug_product)
python scripts/assemble_kl2026_kb.py \
    --mode kl2026 --kl-indices-dir "$KL_DIR" --kl-sources vinmec,drug_monograph \
    --bm25-stopwords auto --out-dir data/kb_kl2026_clinical

# A4 — KL2026 Đầy đủ (3 nguồn KL2026 — 320.417 children)
python scripts/assemble_kl2026_kb.py \
    --mode kl2026 --kl-indices-dir "$KL_DIR" --kl-sources vinmec,drug_monograph,drug_product \
    --bm25-stopwords auto --out-dir data/kb_kl2026_full

# A5 — Hợp nhất Lâm sàng (khuyến nghị chính — 302.626 children)
python scripts/assemble_kl2026_kb.py \
    --mode unified --base-kb-dir data/kb --base-sources byt,duocthu,vimedaqa \
    --kl-indices-dir "$KL_DIR" --kl-sources vinmec,drug_monograph \
    --bm25-stopwords auto --out-dir data/kb_unified_clinical

# A6 — Hợp nhất Toàn phần (đủ 6 nguồn — 369.947 children)
python scripts/assemble_kl2026_kb.py \
    --mode unified --base-kb-dir data/kb --base-sources byt,duocthu,vimedaqa \
    --kl-indices-dir "$KL_DIR" --kl-sources vinmec,drug_monograph,drug_product \
    --bm25-stopwords auto --out-dir data/kb_unified_full
```

### Bước 2 — Chạy `hybrid_rag` không cutoff để thu `.retrieval.jsonl`

> **Bắt buộc giữ `--rag_context_unit parent`:** các thư mục được xuất bởi `assemble_kl2026_kb.py` dùng `kb_children.jsonl` rút gọn (`children_compact: true`) nên không hỗ trợ `--rag_context_unit child`.

Đặt biến mẫu cho biến thể muốn chạy (lặp lại cho `a1`, `a2`, `a3`, `a4`, `a5`, `a6`):

```bash
export OUT_DIR="/content/drive/MyDrive/camec_ablation_vm14k"
export KB_TAG="a5_unified_clin"          # đổi theo biến thể: a1_byt_dt | a2_base | a3_kl_clin | a4_kl_full | a5_unified_clin | a6_unified_full
export KB_DIR="data/kb_unified_clinical" # A2 dùng "data/kb"

python run_pilot.py \
    --dataset vm14k --strategy hybrid_rag \
    --retrieval_mode hybrid --rerank \
    --rag_context_unit parent \
    --kb_dir "$KB_DIR" \
    --index_dir "$KB_DIR/index" \
    --run_tag "${KB_TAG}_nocut" \
    --vm14k_path test/splits/shuffled0/test.jsonl \
    --sample_per_level 0 \
    --model_name qwen3.5-9b \
    --backend local_hf \
    --batch_size 2 --max_tokens 32 \
    --no-enable_thinking \
    --results_dir "$OUT_DIR"
```

*(Trên Colab L4/A100 có sẵn `vllm`, có thể đổi `--backend vllm --batch_size 64` để tăng tốc sinh LLM.)*

### Bước 3 — Quét lại ngưỡng `t*` riêng từng biến thể & chạy lại Pha 2

Do phân bố điểm `bge-reranker-v2-m3` thay đổi theo kho tri thức (đặc biệt với văn bản KL2026 chữ thường và đã lược 37 từ dừng), **phải** quét lại ngưỡng `t*` riêng cho từng biến thể `A1`–`A6`:

```bash
# 1) Quét ngưỡng offline (chỉ CPU, tái sử dụng kết quả zeroshot chung)
python evaluate.py \
    --results_dir "$OUT_DIR/${KB_TAG}_sweep" \
    --cutoff_sweep \
    --sweep_hybrid "$OUT_DIR/vm14k_hybrid_rag-${KB_TAG}_nocut_qwen3.5-9b.jsonl" \
    --sweep_zeroshot "$OUT_DIR/vm14k_zeroshot_qwen3.5-9b.jsonl" \
    --dev_ratio 0.2 --seed 42

# 2) Chạy lại Pha 2 sinh LLM với ngưỡng t* chọn từ cutoff_selection.json (không cần retrieve lại)
python run_pilot.py \
    --dataset vm14k --strategy hybrid_rag \
    --retrieval_mode hybrid --rerank \
    --rag_context_unit parent \
    --kb_dir "$KB_DIR" \
    --index_dir "$KB_DIR/index" \
    --rag_score_threshold <t*> \
    --run_tag "${KB_TAG}_cut" \
    --retrieval_cache "$OUT_DIR/vm14k_hybrid_rag-${KB_TAG}_nocut_qwen3.5-9b.retrieval.jsonl" \
    --vm14k_path test/splits/shuffled0/test.jsonl \
    --sample_per_level 0 \
    --model_name qwen3.5-9b \
    --backend local_hf \
    --batch_size 2 --max_tokens 32 \
    --no-enable_thinking \
    --results_dir "$OUT_DIR"
```

### Bước 4 — Đối chiếu 5 hệ thống bằng `scripts/evaluate_5way.py`

```bash
python scripts/evaluate_5way.py \
    --router_jsonl "$OUT_DIR/vm14k_router_quyet1.0-medium.jsonl" \
    --zeroshot_jsonl "$OUT_DIR/vm14k_zeroshot_qwen3.5-9b.jsonl" \
    --cot_jsonl "$OUT_DIR/vm14k_cot_qwen3.5-9b.jsonl" \
    --rag_jsonl "$OUT_DIR/vm14k_hybrid_rag-${KB_TAG}_nocut_qwen3.5-9b.jsonl" \
    --retrieval_cache "$OUT_DIR/vm14k_hybrid_rag-${KB_TAG}_nocut_qwen3.5-9b.retrieval.jsonl" \
    --manifest_json test/splits/split_manifest.json \
    --router_escalate_threshold 0.35 \
    --rag_score_threshold <t*> \
    --output_dir "$OUT_DIR/eval_5way_${KB_TAG}"
```

### Lưu ý vận hành Google Colab / Kaggle & giới hạn dữ liệu KL2026

- **Đóng gói & nạp từ Google Drive**: Nén từng thư mục KB bằng `tar -cf kb_unified_clinical.tar data/kb_unified_clinical` (không nên nén gzip nặng tốn thời gian vì vector `float32` nén kém), upload lên Google Drive, và giải nén vào ổ đĩa cục bộ Colab `/content/data/` trước khi chạy để tăng tốc đọc I/O.
- **Giới hạn RAM**: Với `kb_children.jsonl` compact, bản `A5` (~302k children) dùng khoảng `~2,6 GB` RAM và `A6` (~370k children) dùng khoảng `~3,0 GB` RAM khi truy xuất — an toàn trên Colab free (`~12,7 GB` System RAM) và Kaggle CPU/GPU. Sau pha 1, `run_pilot.py` tự giải phóng bộ nhớ retriever trước khi nạp LLM.
- **Giới hạn văn bản KL2026 đã biết**: Các tệp `.pkl` dựng sẵn của khóa trước đã `lowercase()` và loại bỏ **37 từ dừng tiếng Việt** (`"không"`, `"và"`, `"của"`, `"là"`, `"trước"`, `"sau"`, ...), đồng thời có một số dấu `# #` do tách tiêu đề markdown; điều này có thể ảnh hưởng nhẹ đến điểm Cross-Encoder và câu phủ định. Nhãn nguồn trong `app/agents/rag_expert.py` đã tách riêng `"Cẩm nang Y khoa (Vinmec)"`, `"Chuyên luận Hoạt chất (Thuốc Biệt Dược)"` và `"Danh mục Thuốc đăng ký (Thuốc Biệt Dược)"` để dễ theo dõi tỷ trọng trích dẫn.
- **Phạm vi đánh giá**: Các biến thể `A3`–`A6` chỉ dùng để đánh giá trên **VM14K** (0% leakage), không dùng cho tập `test` của `ViMedAQA`.
