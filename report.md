# Báo cáo Tổng hợp: Dữ liệu Trích xuất, Chunking, Đánh giá Naive RAG & Hướng đi Tiếp theo

> **Phạm vi báo cáo:** Tập trung vào **2 nguồn tri thức y khoa chính chuẩn Bộ Y tế** đã trích xuất sạch trong workspace ([clinical_guidelines_unified.jsonl](file:///d:/tai_lieu_hoc%20(1)/thesis/pipeline_test_0shot/data/clinical_guidelines_unified.jsonl) và [drug_monographs_unified.jsonl](file:///d:/tai_lieu_hoc%20(1)/thesis/pipeline_test_0shot/data/drug_monographs_unified.jsonl)); lược bỏ các nguồn phụ/dự kiến khác trong [BÁO cáo LẦN 2.docx](file:///d:/tai_lieu_hoc%20(1)/thesis/pipeline_test_0shot/B%C3%81O%20c%C3%A1o%20L%E1%BA%A6N%202.docx). Toàn bộ số liệu dữ liệu & chunking bên dưới được kiểm tra trực tiếp trên các tệp JSONL hiện hành và [chunk_report.json](file:///d:/tai_lieu_hoc%20(1)/thesis/pipeline_test_0shot/data/kb/chunk_report.json).

---

## 1. Kết quả Trích xuất Đối tượng → Thuộc tính → Chunking (2 nguồn chính)

### 1.1. Tổng quan 2 nguồn dữ liệu sau trích xuất

| Nguồn dữ liệu | Tệp dữ liệu | Số tài liệu | Phân loại (`doc_type`) | Độ phủ chuyên khoa | Tổng số từ | Cấu trúc thuộc tính |
|---|---|---:|---|---|---:|---|
| **Phác đồ & Quy trình Bộ Y tế** | `data/clinical_guidelines_unified.jsonl` | **1.426** | `surgical_procedure` (592)<br>`technical_procedure` (506)<br>`clinical_guideline` (328) | 13 chuyên khoa (13 tệp nguồn) | **1.849.975** | 7 trường metadata + 6 trường `sections` |
| **Dược thư Quốc gia Việt Nam (tái bản 2018)** | `data/drug_monographs_unified.jsonl` | **700** | `drug_monograph` (700)<br>*(QĐ `2033/QĐ-BYT`, hiệu lực `2015-05-29`)* | 27 chuyên khoa (`specialty_vm14k`, đa nhãn) | **1.730.888** | 12 trường metadata + 11 trường `sections` (`side_effect` gồm 5 khóa con) |
| **Tổng cộng** | **2 nguồn chính** | **2.126** | **4 loại tài liệu** | — | **3.580.863** | — |

---

### 1.2. Tỉ lệ lấp đầy thuộc tính — Nguồn 1: Phác đồ & Quy trình Bộ Y tế (`n = 1.426`)

#### a. Thuộc tính định danh (Metadata)

| Thuộc tính | Tỉ lệ lấp đầy | Ghi chú |
|---|---:|---|
| `doc_id`, `title`, `specialty`, `doc_type`, `source_file`, `non_empty_sections` | **1.426 / 1.426 (100,00%)** | Đầy đủ và đồng nhất schema 100% |
| `title_inferred` | **1.426 / 1.426 (100,00%)** | `False`: 1.404 (98,46%) \| `True` (tiêu đề suy diễn): 22 (1,54%) |

#### b. Thuộc tính nội dung (`sections`) — Tổng thể & phân tách theo `doc_type`

| Thuộc tính (`section_key`) | Tổng thể (`n=1.426`) | `clinical_guideline` (`n=328`) | `surgical_procedure` (`n=592`) | `technical_procedure` (`n=506`) | Độ dài từ (TB / P50 / Max)* |
|---|---:|---:|---:|---:|---:|
| `overview` | **99,51%** (1.419) | 98,2% (322) | 100,0% (592) | 99,8% (505) | 154,8 / 76 / 11.033 |
| `clinical_paraclinical` | **19,64%** (280) | **79,0%** (259) | 0,0% (0) | 4,2% (21) | 381,9 / 272 / 2.850 |
| `diagnosis` | **21,39%** (305) | **86,6%** (284) | 0,0% (0) | 4,2% (21) | 433,9 / 315 / 3.590 |
| `indication_contraindication` | **64,24%** (916) | 4,9% (16) | **100,0%** (592) | **60,9%** (308) | 102,2 / 79 / 7.847 |
| `treatment_procedure` | **97,55%** (1.391) | 90,2% (296) | 100,0% (592) | 99,4% (503) | 687,1 / 658 / 7.710 |
| `monitoring_complications` | **93,69%** (1.336) | 79,6% (261) | 100,0% (592) | 95,5% (483) | 255,7 / 201 / 2.242 |

*\*Tính trên các section khác rỗng.*

> **Nhận xét chất lượng Nguồn 1 (đã xử lý triệt để so với vòng kiểm tra v2):**
> - Tỉ lệ trống của `clinical_paraclinical` và `diagnosis` ở nhóm quy trình là **đặc trưng cấu trúc văn bản BYT** (quy trình phẫu thuật/kỹ thuật chuẩn chỉ có 4 mục: *Đại cương → Chỉ định/Chống chỉ định → Chuẩn bị & Các bước → Theo dõi & Tai biến*, đạt 100% ở `surgical_procedure`).
> - Các lỗi cấu trúc từng tồn tại ở bản v2 đều đã được khắc phục sạch trên tệp hiện hành: Dị ứng rơi toàn bộ vào `overview` (**0/21**, giảm từ 13), Y học hạt nhân lỗi font mojibake (**0/22**, giảm từ 22), Gây mê tiêu đề dính số thứ tự (**0/503**, giảm từ 75), watermark trong `title` (**0/1.426**, giảm từ 4), `title_inferred` giảm từ 40 xuống **22** (1,54%), và số bản ghi chỉ có `overview` giảm còn **9/1.426** (0,63%).

---

### 1.3. Tỉ lệ lấp đầy thuộc tính — Nguồn 2: Dược thư Quốc gia Việt Nam (`n = 700`)

#### a. Thuộc tính định danh (Metadata)

| Thuộc tính | Tỉ lệ lấp đầy | Ghi chú |
|---|---:|---|
| `doc_id`, `drug_name_vn`, `inn_name`, `doc_type`, `source`, `decision_number`, `effective_date`, `source_page` | **700 / 700 (100,00%)** | `decision_number = 2033/QĐ-BYT`, `effective_date = 2015-05-29` |
| `drug_class` | **697 / 700 (99,57%)** | Phân loại nhóm tác dụng dược lý |
| `specialty_vm14k` | **682 / 700 (97,43%)** | 27 chuyên khoa; cao nhất: Truyền nhiễm (126), Tim mạch (98), Mắt (75), Da liễu (67), Tiêu hóa (62) |
| `atc_code` | **679 / 700 (97,00%)** | Mã phân loại giải phẫu – điều trị – hóa học (WHO ATC) |
| `group_monograph` | **20 / 700 (2,86%)** | Trường tùy chọn gắn chuyên luận nhóm thuốc chung |

#### b. Thuộc tính nội dung (`sections` — 11 trường)

| Thuộc tính (`section_key`) | Tỉ lệ lấp đầy | Độ dài từ (TB / P50 / P90 / Max)* | Ghi chú cấu trúc |
|---|---:|---:|---|
| `precaution_warning` | **100,00%** (700/700) | 284,9 / 245 / 528 / 1.412 | Văn bản thuần |
| `side_effect` | **99,86%** (699/700) | 328,4 / 277 / 636 / 1.143 | `dict` 5 khóa con: `huong_dan_xu_tri` (82,14%), `thuong_gap` (77,43%), `chung` (76,57%), `it_gap` (74,43%), `hiem_gap` (60,86%) |
| `indication` | **99,71%** (698/700) | 109,2 / 79 / 228 / 780 | Văn bản thuần |
| `pharmacology` | **99,43%** (696/700) | 611,5 / 560 / 1.023 / 2.964 | Dược lực học & Dược động học |
| `contraindication` | **99,43%** (696/700) | 57,1 / 41 / 111 / 623 | Văn bản thuần |
| `dosage_administration` | **98,86%** (692/700) | 563,7 / 480 / 1.039 / 2.944 | Liều dùng & Cách dùng |
| `composition_form` | **98,29%** (688/700) | 47,0 / 31 / 86 / 828 | Dạng bào chế & hàm lượng |
| `storage` | **98,00%** (686/700) | 52,1 / 33 / 123 / 455 | Bảo quản & độ ổn định |
| `pregnancy_lactation` | **97,86%** (685/700) | 114,9 / 101 / 186 / 585 | Thời kỳ mang thai & cho con bú |
| `interaction` | **96,14%** (673/700) | 219,9 / 174 / 413 / 1.729 | Tương tác & tương kỵ thuốc |
| `overdose` | **86,43%** (605/700) | 124,8 / 96 / 258 / 1.399 | Quá liều & xử trí |

*\*Tính trên các section khác rỗng.*

---

### 1.4. Kết quả Parent–Child Chunking & Kiểm định Chất lượng (`data/kb/`)

- **Chiến lược chunking:** Phân cấp **Parent–Child** (`Parent ≤ 512` word-token theo `underthesea`, không chồng lấp; `Child ≤ 256` subword theo `demdecuong/vihealthbert-base-word`, chồng lấp `48` subword ~20% trong cùng Parent). Mọi chunk đều gắn **Contextual Prefix** (`[Nguồn | Đối tượng | Mục]`) để chống mơ hồ cục bộ và tự động bảo toàn header bảng Markdown khi cắt qua ranh giới đoạn.
- **Quy trình chạy:** Xử lý **13.165** section có nội dung, bỏ qua **3.091** section rỗng, thời gian build `293,43s` (4 workers).

#### a. Phân bố số lượng & kích thước chunk theo nguồn / `doc_type`

| Nguồn / Loại tài liệu | Tài liệu | Parents | Độ dài Parent (word-tok: TB / P50 / Max) | Children | Tỉ lệ Child / Parent | Độ dài Child (subword: TB / P50 / Max) |
|---|---:|---:|---:|---:|---:|---:|
| `clinical_guideline` | 328 | 2.334 | 297,9 / 308,5 / 512 | 5.418 | 2,32 | 194,0 / 208,0 / 256 |
| `surgical_procedure` | 592 | 3.116 | 231,7 / 195,0 / 512 | 6.625 | 2,13 | 195,1 / 217,0 / 256 |
| `technical_procedure` | 506 | 2.251 | 233,1 / 181,0 / 512 | 4.350 | 1,93 | 191,9 / 206,0 / 256 |
| *Tổng Phác đồ & Quy trình BYT* | *1.426* | *7.701* | — | *16.393* | *2,13* | — |
| `drug_monograph` (*Dược thư QGVN*) | 700 | 8.755 | 212,4 / 161,0 / 512 | 14.286 | 1,63 | 164,6 / 179,0 / 256 |
| **Tổng toàn KB** | **2.126** | **16.456** | **231,02 / 190 / 512** *(P90: 478)* | **30.679** | **1,86** | **180,22 / 199 / 256** *(P90: 250; TB 130,5 từ)* |

*(Trong 16.456 Parents: 8.896 single-child và 7.560 multi-child.)*

#### b. Kiểm định chất lượng chunking

| Tiêu chí kiểm định | Kết quả đo | Trạng thái |
|---|---|---|
| `parents_over_512` (Parent vượt ngưỡng 512 word-token) | **0 / 16.456** | Đạt |
| `children_over_limit` (Child vượt ngưỡng 256 subword ViHealthBERT) | **0 / 30.679** | Đạt |
| `children_with_broken_table_header` (trên 316 Parents / 688 Children có bảng) | **0 / 688** | Đạt |
| `orphan_children` / `childless_parents` (`valid_parent_id_ratio`) | **0 / 0** (`100%`) | Đạt |
| `dup_roman_section_name` (lặp tiền tố kiểu `"Đại cương > I. ĐẠI CƯƠNG"`) | **0** *(đã loại 1.071 ca)* | Đạt |
| `heading_only_children` (Child chỉ chứa tiêu đề) | **12 / 30.679 (0,04%)** *(giảm 96,8% từ 375)* | Đạt |

---

## 2. Đánh giá Kết quả Naive RAG (so sánh Zero-shot) & Tiềm năng Cận trên

### 2.1. Thiết lập thực nghiệm & Ghi chú vận hành
- **Mô hình & tập kiểm thử:** `Gemma3-12B` trên tập **VM14K** (`data-processed-shuffled0.jsonl`, 100% ID câu hỏi duy nhất).
- **Cấu hình Naive RAG:** Truy hồi Dense thuần (`demdecuong/vihealthbert-base-word` + FAISS FlatIP), tìm top-k trên Child (256 subword) → ánh xạ lấy ngữ cảnh Parent (512 word-token) đưa vào prompt (`MCQ_RAG_ZEROSHOT`); chưa dùng BM25, chưa dùng Reranker, chưa đặt ngưỡng lọc điểm.
- **Ghi chú vận hành:** Nhánh `Zero-shot` hoàn tất **3.090** câu; nhánh `Naive RAG` thu được **2.062** câu hợp lệ do giới hạn 14,56 GiB VRAM trên GPU T4 khi chạy song song ViHealthBERT trên GPU + prompt RAG dài (`~1.028` câu dài chạm CUDA OOM; khắc phục bằng `--rag_device cpu` và `max_tokens=32`). Toàn bộ so sánh đối chứng bên dưới thực hiện công bằng trên tập giao sạch **`n_common = 2.062`**.

### 2.2. Bảng so sánh hiệu năng tổng thể & cận trên Oracle Router

| Chiến lược / Bộ định tuyến | Tập câu (`n`) | Accuracy | Δ vs Base (`n=2.062`) | Parse-fail | Latency TB | Tokens TB / câu |
|---|---:|---:|---:|---:|---:|---:|
| `Zero-shot` (toàn tập) | 3.090 | **58,54%** *(Parsed: 58,56%)* | — | 0,03% (1) | 2,83s | 154,9 |
| `Zero-shot` (tập giao sạch — **Base**) | 2.062 | **57,66%** | — | — | — | 150,5 |
| `Naive RAG` (tập giao sạch — **Alt**) | 2.062 | **52,86%** *(Parsed: 53,27%)* | **−4,80%** | 0,78% (16) | 17,19s *(~6,1×)* | 1.538,4 *(10,2×)* |
| `Static Hard / Difficulty Router` | 2.062 | **57,71%** | **+0,05%** | — | — | 178,2 |
| **`Oracle Router (zeroshot → rag)`** *(cận trên)* | 2.062 | **67,41%** | **+9,75%** | — | — | — |
| *(Tham chiếu)* `Oracle Router (zeroshot → cot)`* | 2.714 | **68,09%** *(Base 57,07% → CoT 59,95%)* | **+11,02%** | — | — | 153,8 → 529,1 |

*\*Số liệu đối chứng cùng mô hình Gemma3-12B từ [summary_router_oracle.csv](file:///d:/tai_lieu_hoc%20(1)/thesis/pipeline_test_0shot/results/summary_router_oracle.csv).*

### 2.3. Ma trận bổ trợ 2×2 & Phân rã theo Độ khó (`n_common = 2.062`)

#### a. Ma trận bổ trợ `Zero-shot` vs `Naive RAG`

| Nhóm kết quả | Số câu | Tỉ lệ | Ý nghĩa |
|---|---:|---:|---|
| Cả hai cùng đúng (`both_correct`) | **889** | 43,11% | Kiến thức nội tại & truy hồi đồng thuận |
| Chỉ Zero-shot đúng (`base_only_correct`) | **300** | 14,55% | **RAG gây nhiễu** (đoạn truy hồi lệch ngữ cảnh làm sai câu trả lời) |
| Chỉ Naive RAG đúng (`alt_only_correct`) | **201** | 9,75% | **RAG cứu được** (tri thức ngoài bù đắp lỗ hổng mô hình) |
| Cả hai cùng sai (`both_wrong`) | **672** | 32,59% | Cần nâng cấp chất lượng truy hồi / KG hoặc suy luận đa bước |

#### b. Hiệu năng theo mức độ khó (`summary_router_by_difficulty`)

| Độ khó | `n` | Zero-shot | Naive RAG | Δ (RAG vs ZS) | Oracle Router | Cận trên (+ vs ZS) | Cả 2 đúng / Chỉ ZS / Chỉ RAG / Cả 2 sai |
|---|---:|---:|---:|---:|---:|---:|---|
| `Easy` | 673 | 60,18% | 55,87% | −4,31% | **70,73%** | **+10,55%** | 305 / 100 / 71 / 197 |
| `Medium` | 717 | 58,72% | 55,23% | −3,49% | **68,90%** | **+10,18%** | 323 / 98 / 73 / 223 |
| `Challenging` | 632 | 54,27% | 46,99% | −7,28% | **62,50%** | **+8,23%** | 245 / 98 / 52 / 237 |
| `Hard` | 40 | 50,00% | **52,50%** | **+2,50%** | **62,50%** | **+12,50%** | 16 / 4 / 5 / 15 |

### 2.4. Rút ra từ đánh giá Naive RAG
1. **Không thể kích hoạt Naive RAG đại trà:** Việc ép mọi câu hỏi đi qua Dense thuần làm Accuracy giảm **−4,80%**, tăng token **10,2×** và latency **~6,1×**, vì số câu bị ngữ cảnh nhiễu phá (**300**) lớn hơn số câu được cứu (**201**).
2. **Giá trị bổ trợ thực chất & tiềm năng cho CAMEC:** RAG cứu đúng **201 câu (9,75%)** và **vượt Zero-shot (+2,50%) ở nhóm `Hard`**, đẩy cận trên Oracle lên **67,41% (+9,75%)** — tương đương mức bổ trợ của CoT (+11,02%). Ngược lại, Router tĩnh theo độ khó hầu như vô hiệu (`+0,05%`), chứng minh cần **Hybrid RAG sạch nhiễu** kết hợp **Complexity Router / Judge động**.

---

## 3. Hướng đi Tiếp theo

### 3.1. Thử nghiệm & Tối ưu trên RAG Hybrid

| Hạng mục | Naive RAG (hiện tại) | Hybrid RAG (đề xuất) | Mục tiêu tác động |
|---|---|---|---|
| **Truy hồi ứng viên** | Chỉ Dense (`vihealthbert-base-word`) | **BM25** (`underthesea`, trên `text` chưa mất từ khóa thuốc/ATC/liều) + **Dense** (`BAAI/bge-m3` / `vihealthbert`), trộn qua **RRF** | Khắc phục điểm yếu khớp sai tên thuốc, mã bệnh, chỉ số định lượng |
| **Tái xếp hạng & Lọc nhiễu** | Không có (`top_k` lấy thẳng) | **Cross-Encoder Reranker** (`BAAI/bge-reranker-v2-m3`) + **ngưỡng điểm (`score_threshold`)**: dưới ngưỡng → bỏ ngữ cảnh, fallback `Zero-shot` | Đánh trực tiếp vào **300 câu `base_only_correct`** (cắt nguồn gây nhiễu) |
| **Điều tiết theo `doc_type`** | Trộn đều 30.679 children | Giảm trọng số `surgical_procedure` / `technical_procedure` (chiếm 35,8% KB) cho câu hỏi nội khoa/dược lý thuần | Tránh kéo quy trình kỹ thuật gây nhiễu câu hỏi chẩn đoán/dùng thuốc |
| **Hoàn tất benchmark & 3-Expert Oracle** | 2.062 / 3.090 câu (T4 OOM) | Chạy đủ **3.090/3.090** câu (`--rag_device cpu`, `max_tokens=32`) và đo **Oracle 3 nhánh (`Zero-shot + CoT + Hybrid RAG`)** | Định lượng cận trên đầy đủ cho Complexity Router & Judge trong CAMEC |

---

### 3.2. Trích xuất Bộ ba Quan hệ (Triplets) cho Knowledge Graph (Neo4j)

Hai nguồn dữ liệu đã được tách sạch thành **11 trường Dược thư** (lấp đầy 96,1%–100% ở 10/11 trường) và **6 trường Phác đồ BYT**; do đó mỗi trường ánh xạ trực tiếp sang một tập quan hệ hẹp, tránh trích xuất mù trên văn bản dài hỗn tạp.

#### a. Ánh xạ trực tiếp Trường JSON → Lược đồ Bộ ba `(Subject, Relation, Object)`

| Nguồn | Trường JSON đầu vào (Độ phủ) | Phương pháp trích | Mẫu bộ ba `(Subject) ─[RELATION]→ (Object)` trong Neo4j |
|---|---|---|---|
| **Dược thư QGVN** *(700 thuốc)* | `inn_name` (100%), `atc_code` (97,0%), `drug_class` (99,6%), `specialty_vm14k` (97,4%) | **Luật trực tiếp (Deterministic)** | `(Drug)-[:HAS_INN]->(INN)`<br>`(Drug)-[:HAS_ATC]->(ATC)`<br>`(Drug)-[:BELONGS_TO_CLASS]->(DrugClass)`<br>`(Drug)-[:IN_SPECIALTY]->(Specialty)` |
| **Dược thư QGVN** | `indication` (99,71%) | LLM có cấu trúc theo schema | `(Drug)-[:INDICATED_FOR]->(Disease / Condition)` |
| **Dược thư QGVN** | `contraindication` (99,43%) | LLM có cấu trúc theo schema | `(Drug)-[:CONTRAINDICATED_IN]->(Condition / Population)` |
| **Dược thư QGVN** | `side_effect` dict 5 khóa (99,86%) | Parse dict + LLM tách thực thể | `(Drug)-[:CAUSES_ADR {freq: thuong_gap\|it_gap\|hiem_gap, handling}]->(ADR)` |
| **Dược thư QGVN** | `interaction` (96,14%) | LLM có cấu trúc theo schema | `(Drug)-[:INTERACTS_WITH {mechanism / severity}]->(Drug / DrugClass)` |
| **Dược thư QGVN** | `pregnancy_lactation` (97,86%), `precaution_warning` (100%), `dosage_administration` (98,86%) | LLM có cấu trúc theo schema | `(Drug)-[:CAUTION_IN {context}]->(Population / Condition)`<br>`(Drug)-[:HAS_DOSAGE {route, dose}]->(Disease / Population)` |
| **Phác đồ & Quy trình BYT** *(1.426 tài liệu)* | `clinical_paraclinical` (`clinical_guideline` 79,0%) | LLM có cấu trúc theo schema | `(Disease)-[:HAS_SYMPTOM / HAS_LAB_FINDING]->(ClinicalFinding)` |
| **Phác đồ & Quy trình BYT** | `diagnosis` (`clinical_guideline` 86,6%) | LLM có cấu trúc theo schema | `(Disease)-[:DIAGNOSED_BY / DIFF_DIAGNOSIS]->(Test / Disease)` |
| **Phác đồ & Quy trình BYT** | `indication_contraindication` (`surgical` 100%, `technical` 60,9%) | LLM có cấu trúc theo schema | `(Procedure)-[:INDICATED_FOR / CONTRAINDICATED_IN]->(Condition)` |
| **Phác đồ & Quy trình BYT** | `treatment_procedure` (97,55%) | LLM + **Liên kết nút Thuốc** | `(Disease)-[:TREATED_WITH]->(Drug / Procedure)` *(cầu nối liên nguồn sang Dược thư)* |
| **Phác đồ & Quy trình BYT** | `monitoring_complications` (93,69%) | LLM có cấu trúc theo schema | `(Disease / Procedure)-[:HAS_COMPLICATION]->(Complication)` |

#### b. Quy trình 4 bước xây dựng & tích hợp Neo4j vào CAMEC
1. **Dựng khung xương deterministic (0% ảo giác):** Nạp toàn bộ nút gốc (`Drug`, `Disease`, `Procedure`, `Specialty`, `ATC`, `DrugClass`) và các cạnh metadata từ JSON; mọi nút/cạnh đều giữ thuộc tính truy vết (`doc_id`, `source`, `section_key`).
2. **Trích xuất bộ ba chuyên biệt theo từng `section_key`:** Mỗi section chỉ dùng một prompt/schema hẹp tương ứng đúng quan hệ đích (ví dụ tách riêng `thuong_gap` / `it_gap` / `hiem_gap` từ khóa con của `side_effect`).
3. **Chuẩn hóa & hợp nhất thực thể (Entity Resolution):** Sử dụng bộ từ điển viết tắt y khoa sẵn có (`data/abbreviations_dict.json`, `data/abbreviations_multisource.json`) cùng chuỗi định danh `drug_name_vn ↔ inn_name ↔ atc_code` để hợp nhất thực thể thuốc xuất hiện trong `treatment_procedure` của Phác đồ BYT với nút chuẩn của Dược thư QGVN.
4. **Tích hợp suy luận đa bước vào CAMEC:** Cung cấp truy vấn Cypher multi-hop (ví dụ: *Bệnh → Thuốc điều trị → Chống chỉ định / Tương tác / ADR*) làm nhánh tri thức có cấu trúc song hành cùng Hybrid RAG dưới sự điều phối của **Complexity Router & Judge**.
