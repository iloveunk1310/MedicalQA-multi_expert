# Hướng dẫn Cài đặt & Vận hành Hệ thống MedicalQA Multi-Agent (CAMEC)

Tài liệu hướng dẫn từng bước cách chạy ứng dụng Web kiểm thử hội đồng đa tác tử hỏi-đáp y khoa (`app/main.py` + `static/index.html`) trên máy Windows cục bộ (**Quadro T1000 4 GB VRAM, 16 GB RAM**) và trên **Google Colab (T4 15 GB)**.

---

## 1. Tổng quan Tài nguyên & Những gì đã cài sẵn

### Phân bổ ổ đĩa & bộ nhớ thực tế (đã đo trên máy hiện tại)
| Thành phần | Vị trí | Dung lượng ổ đĩa | Thiết bị / Bộ nhớ khi chạy (`local_4gb`) |
| :--- | :--- | :---: | :--- |
| Gói Python Web bổ sung (`requirements-web.txt`) | Môi trường `minhenv` (ổ `C:`) | ~0,06 GB | — |
| `demdecuong/vihealthbert-base-word` (Cache HF sẵn có) | `C:\Users\Admin\.cache\huggingface\hub` | 1,58 GB | **CPU** (0 MB VRAM, ~0,45 GB RAM) |
| `BAAI/bge-reranker-v2-m3` (Cache HF sẵn có) | `C:\Users\Admin\.cache\huggingface\hub` | 2,14 GB | **GPU fp16** (`rerank_pool=10`) |
| Kho tri thức & Index FAISS + BM25 | `data/kb/` | ~0,25 GB | RAM (~0,35 GB) |
| **`Quyet-1.0-Medium.Q4_K_M.gguf`** (Router local) | `D:\models\quyet\` | **2,783 GB** | **CPU** (`llama-server`, ~3,0 GB RAM, ~4,9–5,9s/câu) |
| **`llama-server.exe`** (`llama.cpp` bản CPU dựng sẵn) | `D:\tools\llama-cpp\` | ~0,03 GB | Chạy tiến trình riêng cổng `8081` |
| **`cloudflared.exe`** (mở link công khai HTTPS) | `D:\tools\cloudflared\` | ~0,056 GB | Chỉ bật khi cần chia sẻ link |

- **VRAM thực đo trên Quadro T1000 (4096 MiB):**
  - Trước khi chạy: `0 MiB / 4096 MiB`
  - Sau khi nạp FastAPI (`HybridRetriever` `local_4gb`): **`2727 MiB / 4096 MiB`**
  - Trong/sau khi xử lý SSE streaming: **`2741 MiB / 4096 MiB`** (dư ~1,35 GB, an toàn không OOM)
- **Dung lượng ổ `D:` còn trống sau khi tải đủ công cụ:** **~99,9 GB**

---

## 2. Cài đặt (nếu thiết lập trên máy mới)

### 2.1. Cài các gói Python bổ sung vào `minhenv`
```powershell
& "C:\Users\Admin\miniconda3\envs\minhenv\python.exe" -m pip install -r requirements-web.txt
```
Kiểm tra nhanh (đảm bảo không hạ phiên bản `torch 2.7.1+cu118`):
```powershell
& "C:\Users\Admin\miniconda3\envs\minhenv\python.exe" -c "import fastapi, uvicorn, openai, dotenv, httpx, torch, transformers, faiss, underthesea; print('OK', torch.__version__, 'cuda:', torch.cuda.is_available())"
```

### 2.2. Tải `Quyet-1.0-Medium.Q4_K_M.gguf`, `llama-server` và `cloudflared` về ổ `D:`
```powershell
& "C:\Users\Admin\miniconda3\envs\minhenv\python.exe" scripts/setup_quyet_local.py --with-cloudflared
```
*(Script tự bỏ qua tệp đã tồn tại; dùng `--dry-run` để xem trước đường dẫn.)*

---

## 3. Cấu hình `.env` và Chuyển đổi Router `local` ↔ `api`

### 3.1. Tạo tệp `.env`
Sao chép `.env.example` thành `.env` và điền khóa API thực tế (tệp `.env` đã nằm trong `.gitignore`):
```powershell
Copy-Item .env.example .env
```
Các biến quan trọng trong `.env`:
```ini
MAS_PROFILE=local_4gb
MAS_ROUTER_MODE=local

# Router Local (ổ D:)
QUYET_MODEL_PATH=D:\models\quyet\Quyet-1.0-Medium.Q4_K_M.gguf
QUYET_SERVER_URL=http://127.0.0.1:8081/v1

# API cho Experts (0-shot, CoT, RAG) và fallback cho Judge/Router
MAS_API_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=sk-REPLACE_ME
MAS_EXPERT_MODEL=gpt-4o-mini

# (Khuyến nghị) Dùng model mạnh hơn / khác họ cho Judge để giảm self-preference bias
MAS_JUDGE_API_BASE_URL=
MAS_JUDGE_API_KEY=
MAS_JUDGE_MODEL=gpt-4o

# (Tùy chọn) Ghi đè riêng cho Router chế độ API
MAS_ROUTER_API_BASE_URL=
MAS_ROUTER_API_KEY=
MAS_ROUTER_API_MODEL=
```

> **Hỗ trợ mọi API chuẩn OpenAI-compatible:**
> - **OpenAI:** `https://api.openai.com/v1`
> - **OpenRouter:** `https://openrouter.ai/api/v1`
> - **Google Gemini:** `https://generativelanguage.googleapis.com/v1beta/openai/`
> - **DeepSeek:** `https://api.deepseek.com/v1`

### 3.2. Ba cách chuyển đổi qua lại giữa Router `local` và `api`
Hệ thống tích hợp sẵn cả hai chế độ cho `ComplexityRouter` (cùng dùng khuôn `choice` 1 chữ cái của `Quyet-1.0-Medium`, không phải trích xuất JSON tự do):

1. **Qua tệp `.env` (khuyến nghị khi đổi mặc định):**
   - Dùng `Quyet-1.0-Medium.Q4_K_M.gguf` trên ổ `D:`: đặt `MAS_ROUTER_MODE=local`
   - Dùng API cloud: đặt `MAS_ROUTER_MODE=api`
2. **Qua biến môi trường PowerShell khi khởi chạy server:**
   ```powershell
   $env:MAS_ROUTER_MODE = "api"    # hoặc "local"
   ```
3. **Đổi nóng trực tiếp trên Giao diện Web (không cần khởi động lại server):**
   - Chọn tại ô **"Chế độ Router (Quyet-1.0-Medium)"**: `Local (Quyet-1.0-Medium GGUF ổ D:)` hoặc `API (OpenAI-compatible)` trước khi bấm **Gửi câu hỏi & Phân tích**.
   - *(Hoặc truyền `"router_mode": "local"` / `"api"` trong body JSON của `POST /api/ask` và `POST /api/ask/stream`.)*

---

## 4. Khởi chạy Hệ thống trên Máy Windows Cục bộ (`local_4gb`)

### Cửa sổ Terminal 1 — Khởi chạy Decision Router `Quyet-1.0-Medium` (chỉ cần khi dùng chế độ `local`)
```powershell
& "D:\tools\llama-cpp\llama-server.exe" -m "D:\models\quyet\Quyet-1.0-Medium.Q4_K_M.gguf" --host 127.0.0.1 --port 8081 --ctx-size 2048 --n-gpu-layers 0
```
Đợi dòng báo server sẵn sàng; có thể kiểm tra bằng:
```powershell
Invoke-RestMethod "http://127.0.0.1:8081/health"
```

### Cửa sổ Terminal 2 — Khởi chạy Backend FastAPI + Giao diện Web
```powershell
$env:MAS_PROFILE = "local_4gb"
& "C:\Users\Admin\miniconda3\envs\minhenv\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Mở trình duyệt tại: **http://127.0.0.1:8000**

Kiểm tra nhanh trạng thái hệ thống:
```powershell
Invoke-RestMethod "http://127.0.0.1:8000/api/health" | ConvertTo-Json -Depth 4
```

### Cửa sổ Terminal 3 (Tùy chọn) — Mở link HTTPS công khai bằng Cloudflare Tunnel
```powershell
& "D:\tools\cloudflared\cloudflared.exe" tunnel --url http://127.0.0.1:8000
```
Copy URL dạng `https://*.trycloudflare.com` được in ra màn hình để gửi cho người kiểm thử.

---

## 5. Khởi chạy trên Google Colab (T4 15 GB)

Xem thêm chi tiết trong [COLAB_KAGGLE.md](COLAB_KAGGLE.md). Tóm tắt 1 cell:
```bash
!pip install -q -r requirements-web.txt
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared
!chmod +x /usr/local/bin/cloudflared

import os
os.environ["MAS_PROFILE"] = "colab_t4"        # Bật GPU cho cả Encoder + Reranker (pool=20)
os.environ["MAS_ROUTER_MODE"] = "api"         # Hoặc "local" nếu đã chạy llama-server cổng 8081
os.environ["MAS_API_BASE_URL"] = "https://api.openai.com/v1"
os.environ["OPENAI_API_KEY"] = "sk-..."
os.environ["MAS_EXPERT_MODEL"] = "gpt-4o-mini"
os.environ["MAS_JUDGE_MODEL"] = "gpt-4o"

!nohup uvicorn app.main:app --host 0.0.0.0 --port 8000 > /tmp/mas_web.log 2>&1 &
!sleep 5 && cloudflared tunnel --url http://127.0.0.1:8000
```

---

## 6. Hướng dẫn Sử dụng Giao diện Web (`http://127.0.0.1:8000`)

1. **Ba chế độ nhập câu hỏi (tabs trên cùng):**
   - **1. Hỏi-đáp Lâm sàng Tự do:** nhập trực tiếp câu hỏi tiếng Việt hoặc bấm chip gợi ý (`LOW` / `MEDIUM` / `HIGH`).
   - **2. Nạp mẫu VM14K:** lọc theo độ khó (`Easy` / `Medium` / `Challenging` / `Hard`) và chọn câu hỏi thực tế từ `test/data-processed-shuffled0.jsonl` (hiện kèm đáp án chuẩn để đối chiếu).
   - **3. Tạo câu hỏi Trắc nghiệm Tự do:** nhập câu hỏi, chọn **Số lượng đáp án (2–8)** → hệ thống tự sinh đúng số ô nhập tương ứng từ `A` đến `H`.
2. **Thanh điều khiển:**
   - **Chế độ Router:** chuyển nhanh giữa `Local (Quyet-1.0-Medium GGUF ổ D:)` và `API`.
   - **Số vòng phản biện tối đa (Judge):** `0` (chỉ chấm 1 lượt), `1` (mặc định — tối đa 1 vòng sửa), `2` (phản biện sâu).
   - **Ngưỡng Rerank Abstain:** bỏ trống để dùng mặc định trong `configs/mas_web.yaml` (`0.5`), hoặc nhập số trong `[0, 1]`.
3. **Xem / Ẩn quá trình suy luận Multi-Agent:**
   - Bấm nút **"Ẩn quá trình suy luận Multi-Agent" / "Hiện quá trình suy luận Multi-Agent"** phía trên khung tiến trình SSE để thu gọn hoặc mở rộng toàn bộ pipeline (Router + xác suất hiệu chuẩn, thẻ nguồn BYT/Dược thư kèm điểm Rerank hoặc badge **`ABSTAIN`**, lập luận song song `E_CoT` vs `E_RAG`, điểm 3 trục và phản biện từng vòng của `Judge`).
   - Thẻ **Kết luận Tổng hợp Cuối cùng** luôn hiển thị kể cả khi khung suy luận đang ẩn.
4. **Nhật ký kiểm toán (Audit Trace):**
   - Mọi lượt hỏi hoàn tất được lưu tự động vào:
     - SQLite (WAL): `results/web_traces/traces.db`
     - JSONL: `results/web_traces/traces.jsonl`
   - Tra cứu lại bằng API: `GET /api/traces` hoặc `GET /api/traces/<trace_id>`.

---

## 7. Chạy Benchmark Lô (Tương thích `evaluate.py`)

Chạy đánh giá định lượng `CAMEC` trên mẫu phân tầng của VM14K (có hỗ trợ **resume** theo `id`):
```powershell
& "C:\Users\Admin\miniconda3\envs\minhenv\python.exe" scripts/run_mas_eval.py `
  --vm14k_path test/data-processed-shuffled0.jsonl `
  --sample_per_level 20 `
  --router_mode local `
  --max_rounds 1 `
  --run_tag pilot `
  --model_label camec_gpt4o
```
Sau đó chạy trực tiếp bộ tổng hợp cũ để so sánh `camec:pilot` với `zeroshot`, `cot`, `hybrid_rag` và cận trên Oracle Router:
```powershell
& "C:\Users\Admin\miniconda3\envs\minhenv\python.exe" evaluate.py --results_dir results --skip_abstractive
```

---

## 8. Kiểm thử Tự động (Unit & API Tests)

Chạy riêng nhóm kiểm thử Multi-Agent Web (17 tests):
```powershell
& "C:\Users\Admin\miniconda3\envs\minhenv\python.exe" -m unittest tests.test_mas_llm_and_config tests.test_mas_orchestrator tests.test_mas_storage_and_eval tests.test_mas_api -v
```

---

## 9. Khắc phục Sự cố Thường gặp

- **Router `local` báo fallback về `MEDIUM`:** kiểm tra Terminal 1 (`llama-server.exe`) đã chạy và `http://127.0.0.1:8081/health` trả HTTP 200 chưa; hoặc chuyển tạm sang `MAS_ROUTER_MODE=api`.
- **Lỗi thiếu API key:** kiểm tra đã sao chép `.env.example` → `.env` và thay `sk-REPLACE_ME` bằng khóa thật cho Experts/Judge.
- **Sợ tràn VRAM trên Quadro T1000 4 GB:** đảm bảo `MAS_PROFILE=local_4gb` (`encoder_device: "cpu"`, `rerank_device: "cuda"`, `rerank_pool: 10`, `max_concurrency: 1`) và `llama-server` dùng `--n-gpu-layers 0`. Nếu vẫn cần giảm thêm VRAM, đổi `rerank_device: "cpu"` trong `configs/mas_web.yaml`.
- **Cổng `8000` hoặc `8081` đã bị chiếm:** đổi cổng trong lệnh `uvicorn --port 8001` hoặc `llama-server --port 8082` (cập nhật `QUYET_SERVER_URL` trong `.env`).
- **Hiệu chỉnh ngưỡng Abstain `t*`:** sau khi hoàn tất chạy `--cutoff_sweep` trên `hybrid_rr` (xem `COLAB_KAGGLE.md`), cập nhật lại `score_threshold` trong `configs/mas_web.yaml`.
