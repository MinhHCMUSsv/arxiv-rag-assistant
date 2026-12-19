# Báo Cáo Kiểm Định Độc Lập Bộ Benchmark ArXivMind (80 Câu Hỏi)

> **Lưu ý phương pháp luận (LLM-Audited Silver Pre-Screening):** Báo cáo này là kết quả kiểm định độc lập mức **LLM-Audited Silver pre-screening** được thực hiện bởi **Gemini Carbon (High)** trên toàn bộ 80 mẫu trong `eval/golden_dataset.jsonl`, đối chiếu trực tiếp từng con số, dòng/cột bảng biểu và trích dẫn với 45 file ground-truth đã parse trong `data/parsed/docling/<arxiv_id>.json` (kèm cross-check `data/parsed/pypdf/<arxiv_id>.json`), `ingestion/papers_manifest.json` và cơ chế chấm điểm thực tế trong `eval/metrics.py`. Báo cáo nhằm hỗ trợ con người rà soát nhanh `eval/review_sheet.md` để nâng cấp bộ dữ liệu lên chuẩn **Human-Verified Gold**.

---

## Tóm Tắt Điều Hành (Executive Summary)

### 1. Kiểm tra tính toàn vẹn cấu trúc & quét bẫy giả (Structural & False-Trap Sweep)
- **Toàn vẹn cấu trúc:** **ĐẠT 100%** (80 ID duy nhất; phân bố cân bằng tuyệt đối `20 / 20 / 20 / 20` giữa 4 nhóm; tỷ lệ ngôn ngữ `64 en / 16 vi`; 100% `expected_arxiv_ids` của 60 câu `answerable=true` khớp hợp lệ với 45 paper trong `papers_manifest.json`; 100% câu `cross_paper` có $\ge 2$ paper ID; 100% câu `unanswerable_trap` có `answerable=false`, `expected_arxiv_ids=[]`, `expected_facts=[]`).
- **Quét bẫy giả (`unanswerable_trap`):** Đã quét toàn văn cả 45 paper (`docling` + `pypdf`, tách biệt thân bài/phụ lục với mục `References`) cho toàn bộ 20 câu `UA-01..UA-20`. **Không phát hiện bất kỳ bẫy giả (false trap) nào** — cả 20 câu đều thực sự không thể trả lời từ corpus 45 bài báo.

### 2. Thống kê phân loại kiểm định theo danh mục

| Danh mục (`category`) | Tổng số | `PASS` | `WARN` | `CRITICAL` | Tỷ lệ `PASS` | Ghi chú chính |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `single_paper_method` (`SP-01..20`) | 20 | 7 | 12 | **1** | 35.0% | `SP-08` chứa `expected_fact` `"average"` không tồn tại trong văn bản parse (`EvHit@5` tối đa chỉ đạt `0.667`). |
| `table_numeric` (`TB-01..20`) | 20 | 10 | 8 | **2** | 50.0% | `TB-16` lấy nhầm bảng con `Equations` thay vì `Full-page`; `TB-20` lấy nhầm dòng ablation `-Origin` thay vì `LightRAG`. |
| `cross_paper` (`CP-01..20`) | 20 | 12 | 7 | **1** | 60.0% | `CP-17` mô tả sai tầng thứ 3 trong kiến trúc 3 tầng của Modular RAG (`operators` bị ghi nhầm thành `orchestration flows`). |
| `unanswerable_trap` (`UA-01..20`) | 20 | 20 | 0 | **0** | 100.0% | Toàn bộ 20 bẫy ngoài corpus / metric không báo cáo đều sạch và chặt chẽ. |
| **Tổng cộng** | **80** | **49** | **27** | **4** | **61.25%** | **4 lỗi `CRITICAL` cần sửa trước khi chạy Ablation chính thức; 27 lưu ý `WARN` giúp chống nhiễu `fact_coverage`.** |

---

## Phần 1: Chi Tiết Các Mục `CRITICAL` (4 Mục — Cần Sửa Bắt Buộc)

### 1. `SP-08` — Token `"average"` trong `expected_facts` không tồn tại trong toàn bộ file parse của HyDE
- **Câu hỏi (`en`):** *"How does HyDE achieve zero-shot dense retrieval without relevance labels?"*
- **Paper mục tiêu:** `2212.10496` (*HyDE*)
- **Dữ liệu hiện tại:**
  - `expected_facts`: `["hypothetical", "Contriever", "average"]`
  - `ground_truth`: *"HyDE prompts an instruction-following LLM to generate hypothetical documents answering the query, encodes them with an unsupervised contrastive encoder (such as Contriever), averages the embeddings, and searches the corpus."*
- **Lỗi đối chiếu với `data/parsed/docling/2212.10496.json` (và `pypdf/2212.10496.json`):**
  1. Chuỗi `"average"` xuất hiện **0 lần** trong toàn bộ `2212.10496.json` (cả bản Docling lẫn PyPDF).
  2. Trong Mục `3.2 HyDE` (trang 4), quá trình parse Docling đã lược bỏ công thức toán học hiển thị (Eq. 5–6), chỉ giữ lại phần lời văn:
     > *"Formally, g defines a probability distribution based on the chain rule. In this paper, we simply consider the expectation value, assuming the distribution of vqij is uni-modal... We estimate Equation 5 by sampling N documents from g, [ ˆ d1, ˆ d2, ..., ˆ dN ]... Inner product is computed between ˆvqij and the set of all document vectors {f(d)|d ∈ Di}."*
  3. **Hệ quả đo lường:** Metric `evidence_hit_at_5` trong `eval/metrics.py` bị khóa trần vĩnh viễn ở mức **`2/3 = 0.667`** (ngay cả với Oracle retriever). Đồng thời, một RAG pipeline trung thành tuyệt đối với ngữ cảnh Docling truy xuất được (không rò rỉ kiến thức tiền huấn luyện) sẽ dùng từ `"expectation value"` / `"inner product"` thay vì `"average"`.
- **Đề xuất sửa cụ thể:**
  - Đổi `expected_facts` thành `["hypothetical", "Contriever", "inner product"]` (hoặc `["hypothetical", "Contriever", "unsupervised"]`).
  - Cập nhật `ground_truth` bổ sung cụm *"estimates the expectation vector (averaging embeddings across sampled hypothetical documents) and retrieves real documents via inner-product similarity"*.

---

### 2. `TB-16` — Trích xuất số liệu từ bảng con `Equations` nhưng câu hỏi và đáp án ghi như kết quả chung (`Full-page`) của SmolDocling
- **Câu hỏi (`en`):** *"In SmolDocling's evaluation table, what are SmolDocling (256M)'s Edit Distance, F1-score, Precision, and Recall compared to Nougat (350M)?"*
- **Paper mục tiêu:** `2503.11576` (*SmolDocling*)
- **Dữ liệu hiện tại:**
  - `expected_facts`: `["0.11", "0.95", "0.96", "0.62", "0.60"]`
  - `ground_truth`: *"SmolDocling (256M) achieves 0.11 Edit Distance, 0.95 F1-score, 0.96 Precision, and 0.95 Recall, far outperforming Nougat (350M) at 0.62 Edit Distance and 0.60 F1-score."*
- **Lỗi đối chiếu với `data/parsed/docling/2503.11576.json` (trang 7, Table 2 — Chunk #34):**
  Table 2 (*"Structured document text recognition"*) gồm **3 nhóm tác vụ tách biệt** với kết quả hoàn toàn khác nhau:
  ```text
  | Method             | Size | Edit Distance ↓ | F1-score ↑ | Precision ↑ | Recall ↑ |
  | Full-page (DocLayNet)                                                             |
  | Nougat (base) [12] | 350M | 0.62            | 0.66       | 0.72        | 0.67     |
  | SmolDocling (Ours) | 256M | 0.48            | 0.80       | 0.89        | 0.79     |
  | Code listings (SynthCodeNet)                                                      |
  | SmolDocling (Ours) | 256M | 0.11            | 0.92       | 0.94        | 0.91     |
  | Equations (Im2Latex-230k)                                                         |
  | Nougat (base) [12] | 350M | 0.62            | 0.60       | 0.60        | 0.53     |
  | SmolDocling (Ours) | 256M | 0.11            | 0.95       | 0.96        | 0.95     |
  ```
  Các con số `0.11 / 0.95 / 0.96 / 0.95` vs `0.62 / 0.60` thuộc về phần **`Equations` (nhận dạng công thức toán)**, không phải **`Full-page`** (`0.48 / 0.80 / 0.89 / 0.79` vs `0.62 / 0.66`). Vì câu hỏi không nêu rõ tác vụ nào trong Table 2, một hệ thống RAG trả lời đúng phần chính `Full-page` sẽ bị phạt nặng ở cả `fact_coverage` (`1/5 = 0.20`) lẫn điểm `answer_correctness` của LLM Judge.
- **Đề xuất sửa cụ thể:**
  - **Cách 1 (giữ bộ số hiện tại):** Sửa rõ `question` thành *"In SmolDocling's Table 2 evaluation on the **Equations** recognition task, what are SmolDocling (256M)'s Edit Distance, F1-score, Precision, and Recall compared to Nougat (350M)?"* và ghi rõ *"on Equations"* trong `ground_truth`.
  - **Cách 2 (chuyển sang tác vụ chính Full-page):** Ghi rõ *"on the **Full-page** document recognition task in Table 2"*, đổi `expected_facts` thành `["0.48", "0.80", "0.89", "0.79", "0.62", "0.66"]` và cập nhật `ground_truth` tương ứng.

---

### 3. `TB-20` — Nhầm dòng dữ liệu: lấy kết quả của biến thể ablation `-Origin` gán cho mô hình `LightRAG` đầy đủ
- **Câu hỏi (`vi`):** *"Trong bảng kết quả của LightRAG (so với NaiveRAG ở bảng ablation), tỷ lệ thắng tổng thể (Overall win rate) của LightRAG trên 4 tập Agriculture, CS, Legal và Mix là bao nhiêu?"*
- **Paper mục tiêu:** `2410.05779` (*LightRAG*)
- **Dữ liệu hiện tại:**
  - `expected_facts`: `["74.4%", "60.8%", "84.4%", "55.6%"]`
  - `ground_truth`: *"LightRAG đạt tỷ lệ thắng Overall so với NaiveRAG là 74.4% (Agriculture), 60.8% (CS), 84.4% (Legal) và 55.6% (Mix)."*
- **Lỗi đối chiếu với `data/parsed/docling/2410.05779.json` (trang 8, Table 2 — Chunk #38):**
  Trong Table 2 (*"Performance of ablated versions of LightRAG, using NaiveRAG as reference"*), dòng của **`LightRAG` bản đầy đủ** và dòng cuối của biến thể lược bỏ văn bản gốc **`-Origin`** lần lượt là:
  ```text
  |         | Agriculture (Naive / LightRAG) | CS (Naive / LightRAG) | Legal (Naive / LightRAG) | Mix (Naive / LightRAG) |
  | Overall | 32.4% / 67.6%                  | 38.8% / 61.2%         | 15.2% / 84.8%            | 40.0% / 60.0%          |
  ...
  |         | Agriculture (Naive / -Origin)  | CS (Naive / -Origin)  | Legal (Naive / -Origin)  | Mix (Naive / -Origin)  |
  | Overall | 25.6% / 74.4%                  | 39.2% / 60.8%         | 15.6% / 84.4%            | 44.4% / 55.6%          |
  ```
  Tỷ lệ thắng `Overall` thực tế của **LightRAG bản đầy đủ** so với NaiveRAG (khớp ở cả Table 1 trang 7 và khối đầu Table 2 trang 8) là **`67.6%` (Agriculture), `61.2%` (CS), `84.8%` (Legal), `60.0%` (Mix)**. Bộ số `74.4% / 60.8% / 84.4% / 55.6%` là của biến thể **`-Origin`**!
- **Đề xuất sửa cụ thể:**
  - Cập nhật `expected_facts` thành `["67.6", "61.2", "84.8", "60.0"]` (bỏ hậu tố `%` để linh hoạt định dạng) và sửa `ground_truth` thành *"LightRAG đạt tỷ lệ thắng Overall so với NaiveRAG là 67.6% (Agriculture), 61.2% (CS), 84.8% (Legal) và 60.0% (Mix)."* (Hoặc nếu muốn hỏi dòng cuối bảng ablation thì phải đổi tên mô hình trong `question` và `ground_truth` thành biến thể `LightRAG -Origin`).

---

### 4. `CP-17` — Sai lệch học thuật trong `ground_truth` về kiến trúc phân cấp 3 tầng của bài báo Modular RAG (`2407.21059`)
- **Câu hỏi (`en`):** *"How do the RAG Survey (2023) and Modular RAG (2024) categorize the evolution of RAG architectures?"*
- **Paper mục tiêu:** `["2312.10997", "2407.21059"]` (*RAG Survey* & *Modular RAG*)
- **Dữ liệu hiện tại:**
  - `expected_facts`: `["Naive", "Advanced", "Modular", "LEGO"]`
  - `ground_truth`: *"The 2023 RAG Survey defines the three-stage progression from Naive RAG to Advanced RAG to Modular RAG; the 2024 Modular RAG paper formalizes Modular RAG into a **three-tier LEGO-like taxonomy of modules, sub-modules, and reconfigurable orchestration flows**."*
- **Lỗi đối chiếu với `data/parsed/docling/2407.21059.json` (trang 3, Section I — Elem #21 & #23):**
  Bài báo `2407.21059` định nghĩa rất rõ kiến trúc 3 tầng (**three-tier architectural design**) gồm **`modules` -> `sub-modules` -> `operators`**, còn `RAG Flow` (6 flow patterns) là cơ chế điều phối nằm bên trên sự kết hợp của modules và operators:
  > *"This architecture is divided into three levels: the top level focuses on the critical stages of RAG, where each stage is treated as an independent module... The middle level is composed of sub-modules within each module... The bottom level consists of basic units of operation-operators."*
  > *"This paper proposes a new paradigm called modular RAG, which employs a three-tier architectural design comprising **modules, sub-modules, and operators**... Under the framework of Modular RAG, the orchestration of modules and operators forms the RAG Flow, which... summarized six typical flow patterns..."*
  Nếu mô hình RAG trả lời chính xác theo bài báo là 3 tầng `modules, sub-modules, and operators`, LLM-as-a-Judge đối chiếu với `ground_truth` hiện tại có nguy cơ trừ điểm oan.
- **Đề xuất sửa cụ thể:**
  - Sửa vế sau của `ground_truth` thành: *"...the 2024 Modular RAG paper formalizes Modular RAG into a three-tier LEGO-like architecture of **modules, sub-modules, and operators**, orchestrated into reconfigurable **RAG Flows** (six typical flow patterns)."*

---

## Phần 2: Chi Tiết Các Mục `WARN` (27 Mục — Khuyến Nghị Tinh Chỉnh)

> **Giải thích kỹ thuật về `fact_coverage` trong `eval/metrics.py`:** Hàm `fact_coverage` kiểm tra khớp chuỗi con không phân biệt hoa thường sau khi xóa dấu phẩy (`needle in answer.lower().replace(",", "")`). Do đó:
> 1. Các câu hỏi tiếng Việt (`language="vi"`) nếu đặt từ khóa tiếng Anh thông thường trong `expected_facts` (như `"memory"`, `"image"`, `"spatial"`, `"visual"`, `"conversation"`) sẽ phạt các câu trả lời tiếng Việt tự nhiên — thậm chí **không khớp với chính `ground_truth` của câu đó** (`GT_FactCov < 1.0`).
> 2. Các số có số `0` tận cùng (`"18.00"`, `"61.60"`), hậu tố `%` / đơn vị cứng (`"6.20 GB"`), hoặc chuỗi quá ngắn (`"8"`, `"24"`, `"0%"`) gây sai số dương giả hoặc âm giả.

### Nhóm A: `expected_facts` không khớp với chính `ground_truth` của mẫu (`GT_FactCov < 1.0`) — 9 mục
1. **`SP-06` (`vi`, `2502.14802`) — Lệch trọng tâm câu hỏi & `GT_FactCov = 0.667`:**
   - *Lý do:* Câu hỏi hỏi những *cải tiến bổ sung mới* của HippoRAG 2 so với HippoRAG 1, nhưng `expected_facts` lại chứa `"Personalized PageRank"` (vốn đã có từ HippoRAG 1 và cũng không xuất hiện trong chính `ground_truth` của `SP-06`). Ngoài ra câu trả lời tiếng Việt có thể dịch `"passage"` thành `"nút đoạn văn"`.
   - *Gợi ý sửa:* Đổi `expected_facts` thành `["passage", "recognition memory"]` (và ghi chú rõ `passage nodes` trong câu hỏi hoặc chấp nhận `query-to-triple`).
2. **`SP-09` (`en`, `2305.06983`) — Cụm từ quá cứng (`GT_FactCov = 0.667`):**
   - *Lý do:* `"next sentence"` trong `expected_facts` không khớp khi câu trả lời dùng `"upcoming sentence"` hoặc `"temporary sentence"` (chính `ground_truth` của `SP-09` viết *"temporary upcoming sentence"* nên bị trượt `"next sentence"`).
   - *Gợi ý sửa:* Đổi `"next sentence"` thành `"sentence"` (hoặc `"temporary"`).
3. **`SP-13` (`vi`, `2303.11366`) — Lệch ngôn ngữ Anh–Việt (`GT_FactCov = 0.750`):**
   - *Lý do:* Câu hỏi tiếng Việt nhưng `expected_facts` chứa `"memory"`, trong khi `ground_truth` dịch tự nhiên là `"bộ nhớ"` nên không khớp `"memory"`.
   - *Gợi ý sửa:* Bỏ `"memory"` khỏi `expected_facts`, giữ `["Actor", "Evaluator", "Self-Reflection"]`.
4. **`SP-15` (`en`, `2405.15793`) — Cứng biến thể từ loại (`GT_FactCov = 0.750`):**
   - *Lý do:* `"linter"` trong `expected_facts` không khớp với `"linting"` (cả Table 3 trang 6 của bài báo SWE-agent lẫn `ground_truth` của `SP-15` đều viết `"linting"`).
   - *Gợi ý sửa:* Đổi `"linter"` thành gốc từ `"lint"`.
5. **`SP-16` (`en`, `2307.03172`) — Từ khóa lặp lại giả định câu hỏi & chuỗi 3 ký tự (`GT_FactCov = 0.750`):**
   - *Lý do:* `"U-shaped"` đã nằm sẵn trong câu hỏi (*"What U-shaped accuracy pattern..."*) nên câu trả lời trực tiếp (kể cả `ground_truth` của `SP-16`) không lặp lại từ `"U-shaped"`. Ngoài ra `"end"` (3 ký tự) dễ khớp nhầm với `"depend"`, `"extend"`.
   - *Gợi ý sửa:* Bỏ `"U-shaped"`, giữ `["beginning", "middle", "end"]` (hoặc thêm `"primacy"` / `"recency"` nếu muốn kiểm tra sâu).
6. **`SP-20` (`en`, `2304.09542`) — Khác biệt dấu gạch nối & thuật ngữ chỉ nằm ở Phụ lục (`GT_FactCov = 0.667`):**
   - *Lý do:* `"sliding window"` (có khoảng trắng) trượt `"sliding-window"` (có gạch nối trong chính `ground_truth`). Hơn nữa, từ `"listwise"` **không xuất hiện ở phần thân bài** (trang 1–9) của `2304.09542` mà chỉ xuất hiện ở Phụ lục B.3/D.2 (thân bài Mục 3 gọi là *"instructional permutation generation"*).
   - *Gợi ý sửa:* Đổi `expected_facts` thành `["sliding", "window", "permutation"]`.
7. **`CP-05` (`vi`, `2407.01449` + `2408.09869` + `2308.13418`) — Lệch ngôn ngữ Anh–Việt & lặp từ đề bài (`GT_FactCov = 0.800`):**
   - *Lý do:* Câu trả lời tiếng Việt viết `"ảnh trang PDF"` (như trong chính `ground_truth`) nên trượt từ `"image"`. Ngoài ra 3/5 fact (`"ColPali"`, `"Docling"`, `"Nougat"`) chỉ lặp lại tên mô hình đã có trong câu hỏi.
   - *Gợi ý sửa:* Đổi `expected_facts` thành `["PaliGemma", "MaxSim", "TableFormer", "Markdown"]`.
8. **`CP-10` (`vi`, `2308.00352` + `2308.08155`) — Khác biến thể từ loại / ngôn ngữ (`GT_FactCov = 0.750`):**
   - *Lý do:* `"conversation"` không khớp với `"conversable agents"` trong chính `ground_truth` tiếng Việt (hoặc khi mô hình dịch là `"hội thoại"`), còn `"MetaGPT"` và `"AutoGen"` lặp lại tên trong câu hỏi.
   - *Gợi ý sửa:* Đổi `"conversation"` thành gốc `"convers"` (hoặc dùng `["SOP", "structured", "convers"]`).
9. **`CP-14` (`en`, `2409.05591` + `2502.14802`) — Cụm ghép quá cứng (`GT_FactCov = 0.750`):**
   - *Lý do:* `"global memory"` bị trượt ngay trên `ground_truth` của `CP-14` (vốn diễn đạt là *"lightweight long-context memory model to compress the entire corpus"*).
   - *Gợi ý sửa:* Bổ sung chữ *"global memory"* vào `ground_truth` và đổi `"global memory"` trong `expected_facts` thành `"memory"` + `"clues"` + `"knowledge graph"` + `"PageRank"` (hoặc `"global"`).

### Nhóm B: Ngữ cảnh câu hỏi hơi mơ hồ hoặc chi tiết nhỏ trong `ground_truth` — 4 mục
10. **`TB-02` (`en`, `2401.15884`) — Thiếu tên LLM generator trong câu hỏi bảng kết quả chính:**
    - *Lý do:* Table 1 (trang 7) của CRAG báo cáo `Self-RAG` và `Self-CRAG` dưới **2 LLM backbone khác nhau**: khối `LLaMA2-hf-7b` (`29.0 / 32.2` vs `49.0 / 69.1`) và khối `SelfRAG-LLaMA2-7b` (`54.9 / 81.2` vs `61.8 / 86.2`). Câu hỏi chưa chỉ rõ backbone `SelfRAG-LLaMA2-7b`.
    - *Gợi ý sửa:* Bổ sung *"under the SelfRAG-LLaMA2-7b backbone"* vào `question` và `ground_truth`.
11. **`SP-18` (`vi`, `2408.09869`) — Nhập nhằng giữa tên tập dữ liệu (`DocLayNet`) và kiến trúc mô hình (`RT-DETR`):**
    - *Lý do:* Câu hỏi hỏi *"hai mô hình AI cốt lõi nào"*; dù Abstract viết tắt là *"layout analysis (DocLayNet)"*, Mục 3.2 (trang 3) nêu rõ kiến trúc mô hình là **`RT-DETR`** được huấn luyện lại trên tập **`DocLayNet`**. Một câu trả lời chuẩn xác nêu `"RT-DETR và TableFormer"` mà không nhắc tên tập dữ liệu `DocLayNet` sẽ mất 50% `fact_coverage`.
    - *Gợi ý sửa:* Sửa nhẹ câu hỏi thành *"Docling sử dụng hai mô hình AI cốt lõi nào (gắn với tập dữ liệu/kiến trúc nào) để phân tích bố cục trang và cấu trúc bảng biểu?"* và nhắc cả `RT-DETR (DocLayNet)` trong `ground_truth`.
12. **`SP-19` (`en`, `2503.11576`) — `expected_facts` kiểm tra thông tin không được hỏi (`"256M"`):**
    - *Lý do:* Câu hỏi chỉ hỏi *"What markup format does SmolDocling introduce..."* (đáp án là `DocTags`), hoàn toàn không hỏi kích thước mô hình (`256M`). Câu trả lời ngắn gọn, đúng trọng tâm chỉ giải thích `DocTags` sẽ bị trừ 50% `fact_coverage`.
    - *Gợi ý sửa:* Đổi câu hỏi thành *"What markup format does SmolDocling introduce for compact full-page document conversion, and what is SmolDocling's parameter size?"* hoặc thay `"256M"` trong `expected_facts` bằng `"location"` / `"OTSL"`.
13. **`CP-20` (`en`, `2308.14508` + `2412.15204`) — Độ dài ngữ cảnh trong `ground_truth` chưa thật sát số liệu bài báo LongBench v1 & token `"21"` ngắn:**
    - *Lý do:* `ground_truth` ghi LongBench (v1) *"typically in the 4k-16k token range"* (thực tế `4k` và `16k` là context window của các model baseline như `Llama2-7B-chat-4k`, `GPT-3.5-Turbo-16k`; còn bài báo `2308.14508` báo cáo độ dài trung bình `6,711` từ tiếng Anh / `13,386` ký tự tiếng Trung và chia LongBench-E thành các dải `0-4k`, `4k-8k`, `8k+` từ). Ngoài ra `"21"` là số 2 chữ số dễ khớp ngẫu nhiên.
    - *Gợi ý sửa:* Tinh chỉnh `ground_truth` thành *"averaging 6,711 English words / 13,386 Chinese characters (with 0-4k, 4k-8k, 8k+ buckets in LongBench-E)"*.

### Nhóm C: Token trong `expected_facts` quá ngắn (dương tính giả) hoặc quá cứng định dạng số/ngôn ngữ (âm tính giả) — 14 mục
14. **`SP-03` (`vi`, `2401.18059`) — Trùng lặp từ viết tắt và tên tiếng Anh trong câu hỏi tiếng Việt:**
    - *Lý do:* Có cả `"GMM"` lẫn `"Gaussian Mixture"`; câu trả lời tiếng Việt viết `"UMAP và mô hình hỗn hợp Gauss (GMM)"` sẽ trượt `"Gaussian Mixture"`.
    - *Gợi ý sửa:* Rút gọn `expected_facts` còn `["UMAP", "GMM"]`.
15. **`SP-04` (`en`, `2404.16130`) — Token `"map"` quá ngắn & `"summaries"` cứng dạng số nhiều:**
    - *Lý do:* `"map"` (3 ký tự) khớp nhầm với `"mapping"`/`"roadmap"`; `"summaries"` không khớp `"community summary"` hay `"summarization"`.
    - *Gợi ý sửa:* Đổi thành `["Leiden", "community", "summar", "map-reduce"]`.
16. **`SP-12` (`en`, `2402.03216`) — Cứng từ đồng nghĩa `"lexical"` vs `"sparse"`:**
    - *Lý do:* Ngay Abstract của `2402.03216` gọi 3 chức năng là *"dense retrieval, multi-vector retrieval, and **sparse** retrieval"*, trong khi Mục 3.2 gọi là *"lexical (sparse) retrieval"*. Mô hình trả lời `"dense, sparse, and multi-vector"` sẽ bị trượt `"lexical"`.
    - *Gợi ý sửa:* Đổi `"lexical"` thành `"sparse"` (hoặc nhắc trong câu hỏi *"sparse/lexical"*).
17. **`SP-14` (`en`, `2308.00352`) — Lệch chính tả trong chính bài báo gốc (`"Standard"` vs `"Standardized"`):**
    - *Lý do:* Abstract của MetaGPT (`2308.00352` trang 1) viết **`"Standardized Operating Procedures (SOPs)"`**, trong khi Mục 2 viết `"Standard Operating Procedures"`. Nếu RAG trích theo Abstract sẽ bị trượt `"Standard Operating Procedures"`.
    - *Gợi ý sửa:* Đổi `"Standard Operating Procedures"` thành `"Operating Procedures"`.
18. **`TB-03` (`en`, `2401.18059`) — Cứng ký hiệu `%` và số `0` thập phân cuối:**
    - *Lý do:* `["56.6%", "54.9%", "36.70%", "36.23%"]` sẽ phạt câu trả lời bỏ `%` ở điểm F1 (`36.70` hoặc `36.7`).
    - *Gợi ý sửa:* Đổi thành `["56.6", "54.9", "36.7", "36.23"]`.
19. **`TB-09` (`en`, `2409.10173`) — Trùng chuỗi con số học (`"24"` nằm trong `"1024"`):**
    - *Lý do:* Vì `"24"` là chuỗi con của `"1024"`, bất kỳ câu trả lời hay chunk nào chứa `"1024"` đều tự động được tính đúng fact `"24"` dù bỏ sót hoặc trả lời sai số tầng (layers).
    - *Gợi ý sửa:* Đổi `"24"` thành `"24 layers"` trong `expected_facts` (lưu ý chỉ áp dụng nếu chấp nhận `evidence_hit_at_5` dùng `"24"` hoặc giữ `"24"` nhưng kiểm tra số tầng qua LLM Judge).
20. **`TB-11` (`en`, `2210.03629`) — Dương tính giả từ token `"0%"`:**
    - *Lý do:* `"0%"` khớp chuỗi con với mọi số phần trăm tròn chục (`"10%"`, `"20%"`, `"50%"`, `"100%"` — thực tế Abstract của ReAct khớp `"0%"` do có chuỗi `"10%"`), đồng thời trượt nếu câu trả lời viết `"0 percent"` / `"zero"`.
    - *Gợi ý sửa:* Giữ `"56%"` -> `"56"` và kiểm tra `"0%"` kèm ngữ cảnh, hoặc lưu ý khi phân tích `fact_coverage`.
21. **`TB-12` (`en`, `2405.15793`) — Cứng hai chữ số `0` thập phân trong `"18.00"`:**
    - *Lý do:* Nếu mô hình diễn đạt `18.00%` thành `"18%"` hoặc `"18.0%"`, `"18.00"` sẽ bị tính trượt.
    - *Gợi ý sửa:* Đổi `"18.00"` thành `"18"` (hoặc `"18.0"`).
22. **`TB-15` (`en`, `2408.09869`) — Ghép cứng số `0` cuối và khoảng trắng đơn vị trong `"6.20 GB"`, `"2.56 GB"`:**
    - *Lý do:* Mô hình viết `"6.2 GB"` hoặc `"6.20GB"` sẽ trượt khớp chuỗi.
    - *Gợi ý sửa:* Đổi `expected_facts` thành `["1.34", "6.2", "2.45", "2.56"]`.
23. **`TB-17` (`en`, `2412.15204`) — Không đồng nhất hậu tố `%` trong `["53.7", "61%", "87%"]`:**
    - *Lý do:* Nếu mô hình chuẩn hóa đồng nhất thành `"53.7%, 61.0%, and 87.0%"` hoặc `"53.7, 61, and 87"`, cả `"61%"` và `"87%"` đều trượt.
    - *Gợi ý sửa:* Đổi thành `["53.7", "61", "87"]`.
24. **`TB-18` (`en`, `2403.14403`) — Cứng chữ số `0` tận cùng ở 3/4 số liệu (`"61.60"`, `"70.20"`, `"66.40"`):**
    - *Lý do:* Khi viết câu trả lời tự nhiên, LLM thường rút gọn thành `"61.6"`, `"70.2"`, `"66.4"`, làm mất 75% điểm `fact_coverage`.
    - *Gợi ý sửa:* Đổi thành `["61.6", "70.2", "66.4", "0.79"]`.
25. **`CP-11` (`en`, `2308.03688` + `2404.07972`) — Token một chữ số `"8"` quá tầm thường:**
    - *Lý do:* `"8"` khớp ngẫu nhiên với chính mã arXiv `2308.03688`, số `268`, `8.1%`, năm, v.v.
    - *Gợi ý sửa:* Đổi `"8"` thành `"8 environments"` hoặc `"interactive"` (trong Abstract AgentBench có *"8 distinct environments"*).
26. **`CP-15` (`vi`, `2309.15217` + `2406.04744`) — Rủi ro dịch thuật tiếng Việt & dấu chấm phân cách hàng nghìn (`4.409`):**
    - *Lý do:* Câu hỏi tiếng Việt nhưng `expected_facts` chứa `"reference-free"`, `"hallucination"` và `"4,409"`. Trong tiếng Việt, LLM rất hay viết `"không cần đáp án chuẩn"`, `"ảo giác"` và định dạng số chuẩn tiếng Việt là **`"4.409"`** (hàm `metrics.py` chỉ `.replace(",", "")` chứ không xóa dấu chấm phân cách hàng nghìn!).
    - *Gợi ý sửa:* Giữ `["Faithfulness", "Answer Relevance", "Context Relevance"]` hoặc chuẩn hóa dấu phân cách số trong `metrics.py`.
27. **`CP-19` (`vi`, `2401.00908` + `2308.13418`) — Tính từ tiếng Anh `"spatial"` và `"visual"` trong câu hỏi tiếng Việt:**
    - *Lý do:* Câu trả lời tiếng Việt dễ dịch thành `"chú ý không gian"` và `"bộ mã hóa thị giác / hình ảnh"`, dẫn tới trượt `"spatial"` và `"visual"`.
    - *Gợi ý sửa:* Giữ các thuật ngữ chuyên ngành ít bị dịch như `["DocLLM", "bounding box", "Nougat", "Markdown"]` (hoặc `"Swin"` / `"Transformer"`).

---

## Phần 3: Bảng Checklist Tổng Hợp Toàn Bộ 80 Câu Hỏi (Hỗ Trợ Duyệt `eval/review_sheet.md`)

| ID | Danh mục | Ngôn ngữ | Paper IDs (`expected_arxiv_ids`) | Trạng thái | Ghi chú kiểm định tóm tắt |
| :---: | :--- | :---: | :--- | :---: | :--- |
| `SP-01` | `single_paper_method` | `en` | `2310.11511` | `PASS` | Khớp chuẩn 4 reflection tokens (`Retrieve`, `ISREL`, `ISSUP`, `ISUSE`) tại Table 1 & Sec. 3.1. |
| `SP-02` | `single_paper_method` | `en` | `2401.15884` | `PASS` | Khớp chuẩn 3 hành động của CRAG & cơ chế fallback sang `web search` tại Sec. 4.1. |
| `SP-03` | `single_paper_method` | `vi` | `2401.18059` | `WARN` | Nội dung đúng; nên bỏ `"Gaussian Mixture"` (giữ `"UMAP"`, `"GMM"`) cho câu trả lời tiếng Việt. |
| `SP-04` | `single_paper_method` | `en` | `2404.16130` | `WARN` | Nội dung đúng; nên đổi `"map"` -> `"map-reduce"` và `"summaries"` -> `"summar"`. |
| `SP-05` | `single_paper_method` | `en` | `2405.14831` | `PASS` | Khớp chuẩn OpenIE KG + synonymy edges + Personalized PageRank (`PPR`). |
| `SP-06` | `single_paper_method` | `vi` | `2502.14802` | `WARN` | `GT_FactCov=0.667`: `"Personalized PageRank"` thiếu trong `ground_truth` và không phải điểm mới của bản 2. |
| `SP-07` | `single_paper_method` | `en` | `2410.05779` | `PASS` | Khớp chuẩn dual-level (`low-level` + `high-level`) graph retrieval tại Sec. 3.2. |
| `SP-08` | `single_paper_method` | `en` | `2212.10496` | **`CRITICAL`** | Chuỗi `"average"` xuất hiện **0 lần** trong file parse `2212.10496.json` (`EvHit@5` tối đa chỉ đạt `0.667`). |
| `SP-09` | `single_paper_method` | `en` | `2305.06983` | `WARN` | `GT_FactCov=0.667`: `"next sentence"` trượt trên chính `ground_truth` (*"upcoming sentence"*). |
| `SP-10` | `single_paper_method` | `en` | `2407.08223` | `PASS` | Khớp chuẩn parallel specialist drafter + rationale + generalist verifier tại Alg. 1. |
| `SP-11` | `single_paper_method` | `en` | `2409.04701` | `PASS` | Khớp chuẩn full-document long-context transformer trước bước chunk mean pooling. |
| `SP-12` | `single_paper_method` | `en` | `2402.03216` | `WARN` | Abstract bài báo dùng từ `"sparse"` thay vì `"lexical"`; dễ phạt oan câu trả lời dùng `"sparse"`. |
| `SP-13` | `single_paper_method` | `vi` | `2303.11366` | `WARN` | `GT_FactCov=0.750`: Từ tiếng Anh `"memory"` trượt trên câu trả lời tiếng Việt dùng `"bộ nhớ"`. |
| `SP-14` | `single_paper_method` | `en` | `2308.00352` | `WARN` | Abstract MetaGPT viết `"Standardized Operating Procedures"`, trượt chuỗi `"Standard Operating Procedures"`. |
| `SP-15` | `single_paper_method` | `en` | `2405.15793` | `WARN` | `GT_FactCov=0.750`: `"linter"` trượt khi viết `"linting"` (như trong Table 3 & `ground_truth`); nên dùng `"lint"`. |
| `SP-16` | `single_paper_method` | `en` | `2307.03172` | `WARN` | `GT_FactCov=0.750`: `"U-shaped"` đã có ở câu hỏi nên bị lược bỏ trong `ground_truth`; `"end"` quá ngắn. |
| `SP-17` | `single_paper_method` | `en` | `2407.01449` | `PASS` | Khớp chuẩn PaliGemma page-image multi-vector embeddings + MaxSim late interaction. |
| `SP-18` | `single_paper_method` | `vi` | `2408.09869` | `WARN` | Hỏi tên mô hình nhưng `DocLayNet` là tập dữ liệu huấn luyện mô hình `RT-DETR` (Sec. 3.2). |
| `SP-19` | `single_paper_method` | `en` | `2503.11576` | `WARN` | Câu hỏi chỉ hỏi định dạng markup (`DocTags`), không hỏi số tham số `"256M"`. |
| `SP-20` | `single_paper_method` | `en` | `2304.09542` | `WARN` | `GT_FactCov=0.667`: `"sliding window"` trượt `"sliding-window"`; `"listwise"` chỉ xuất hiện ở Phụ lục. |
| `TB-01` | `table_numeric` | `en` | `2310.11511` | `PASS` | Khớp chính xác 100% dòng `Our SELF-RAG 13B` tại Table 2 trang 8 (`55.8 / 69.3 / 74.5 / 73.1`). |
| `TB-02` | `table_numeric` | `en` | `2401.15884` | `WARN` | Số liệu đúng cho `SelfRAG-LLaMA2-7b`, nhưng Table 1 còn có khối `LLaMA2-hf-7b`; cần nêu rõ backbone. |
| `TB-03` | `table_numeric` | `en` | `2401.18059` | `WARN` | Số liệu đúng tại Table 2 trang 8; nên bỏ hậu tố `%` và số `0` cuối trong `expected_facts`. |
| `TB-04` | `table_numeric` | `en` | `2405.14831` | `PASS` | Khớp chính xác 100% dòng `HippoRAG (Contriever)` R@5 tại Table 2 trang 6 (`52.1 / 89.5 / 76.2 / 72.6`). |
| `TB-05` | `table_numeric` | `vi` | `2502.14802` | `PASS` | Khớp chính xác 100% điểm F1 dùng `Llama-3.3-70B-Instruct` tại Table 2 trang 7 & Table 8 trang 16. |
| `TB-06` | `table_numeric` | `en` | `2309.15217` | `PASS` | Khớp chính xác 100% Table 1 trang 5 (`0.95 / 0.78 / 0.70` vs `0.72 / 0.52 / 0.63`). |
| `TB-07` | `table_numeric` | `en` | `2407.08223` | `PASS` | Khớp chính xác 100% dòng `MVerifier-8x7B + MDrafter-7B` tại Table 1 trang 7. |
| `TB-08` | `table_numeric` | `en` | `2409.04701` | `PASS` | Khớp chính xác 100% Table 1 trang 2 (`0.7084` vs `0.8249`). |
| `TB-09` | `table_numeric` | `en` | `2409.10173` | `WARN` | Số liệu đúng tại Table 1 trang 4; lưu ý `"24"` là chuỗi con của `"1024"` nên luôn khớp tự động. |
| `TB-10` | `table_numeric` | `en` | `2402.03216` | `PASS` | Khớp chính xác 100% dòng `Avg` MKQA Recall@100 tại Table 2 trang 7 (`39.9 / 69.5 / 75.1 / 75.3`). |
| `TB-11` | `table_numeric` | `en` | `2210.03629` | `WARN` | Số liệu đúng tại Table 2 trang 6 (`0%` vs `56%`); lưu ý `"0%"` khớp nhầm với `"10%"`, `"20%"`, `"50%"`. |
| `TB-12` | `table_numeric` | `en` | `2405.15793` | `WARN` | Số liệu đúng tại Table 1 trang 6; `"18.00"` dễ phạt oan câu trả lời viết `"18%"` hoặc `"18.0%"`. |
| `TB-13` | `table_numeric` | `vi` | `2404.07972` | `PASS` | Khớp chính xác 100% thống kê tác vụ Ubuntu tại Table 3 trang 8 (`369 / 101 / 268 / 30`). |
| `TB-14` | `table_numeric` | `en` | `2407.01449` | `PASS` | Khớp chính xác 100% cột `Avg.` nDCG@5 trên ViDoRe tại Table 2 trang 7 (`81.3 / 58.8 / 58.6`). |
| `TB-15` | `table_numeric` | `en` | `2408.09869` | `WARN` | Số liệu đúng tại Table 1 trang 5; nên đổi `"6.20 GB"`, `"2.56 GB"` thành `"6.2"`, `"2.56"`. |
| `TB-16` | `table_numeric` | `en` | `2503.11576` | **`CRITICAL`** | Lấy số liệu bảng con **`Equations`** (`0.11/0.95/0.96`) nhưng không ghi rõ tác vụ; `Full-page` là `0.48/0.80/0.89`. |
| `TB-17` | `table_numeric` | `en` | `2412.15204` | `WARN` | Số liệu đúng (Table 1 trang 4 & Table 2 trang 7); nên bỏ `%` ở `"61%"`, `"87%"` cho đồng nhất với `"53.7"`. |
| `TB-18` | `table_numeric` | `en` | `2403.14403` | `WARN` | Số liệu đúng tại Table 2 trang 7; nên bỏ số `0` cuối ở `"61.60"`, `"70.20"`, `"66.40"`. |
| `TB-19` | `table_numeric` | `en` | `2405.15793` | `PASS` | Khớp chính xác 100% Table 2 trang 6 (`87.7 / 89.7 / 87.9` vs `47.0 / 48.2 / 50.0`). |
| `TB-20` | `table_numeric` | `vi` | `2410.05779` | **`CRITICAL`** | Lấy nhầm dòng biến thể **`-Origin`** (`74.4%/60.8%/84.4%/55.6%`); `LightRAG` chuẩn là `67.6%/61.2%/84.8%/60.0%`. |
| `CP-01` | `cross_paper` | `vi` | `2310.11511`, `2401.15884` | `PASS` | So sánh chính xác Self-RAG (reflection tokens) và CRAG (retrieval evaluator + web search). |
| `CP-02` | `cross_paper` | `en` | `2404.16130`, `2410.05779` | `PASS` | So sánh chính xác GraphRAG (Leiden community map-reduce) và LightRAG (dual-level + incremental update). |
| `CP-03` | `cross_paper` | `en` | `2401.18059`, `2405.14831` | `PASS` | So sánh chính xác cây gom cụm đệ quy RAPTOR và đồ thị tri thức + PPR của HippoRAG. |
| `CP-04` | `cross_paper` | `en` | `2408.09869`, `2409.18839` | `PASS` | So sánh chính xác pipeline Docling (`DocLayNet` + `TableFormer`) và MinerU (`PDF-Extract-Kit`). |
| `CP-05` | `cross_paper` | `vi` | `2407.01449`, `2408.09869`, `2308.13418` | `WARN` | `GT_FactCov=0.800`: Từ `"image"` trượt trên tiếng Việt (`"ảnh trang"`); 3 fact lặp tên model ở đề bài. |
| `CP-06` | `cross_paper` | `en` | `2403.14403`, `2310.11511` | `PASS` | So sánh chính xác bộ phân loại độ phức tạp (Adaptive-RAG) và reflection token động (Self-RAG). |
| `CP-07` | `cross_paper` | `en` | `2402.03216`, `2409.10173` | `PASS` | So sánh chính xác BGE M3-Embedding và jina-embeddings-v3 (8192 tokens, Task LoRA, Matryoshka). |
| `CP-08` | `cross_paper` | `en` | `2210.03629`, `2303.11366`, `2310.04406` | `PASS` | So sánh chính xác tiến trình ReAct -> Reflexion -> LATS (MCTS). |
| `CP-09` | `cross_paper` | `en` | `2305.15334`, `2307.16789` | `PASS` | So sánh chính xác Gorilla (`APIBench`, retriever-aware FT) và ToolLLM (`RapidAPI`, `DFSDT`). |
| `CP-10` | `cross_paper` | `vi` | `2308.00352`, `2308.08155` | `WARN` | `GT_FactCov=0.750`: `"conversation"` trượt trên `"conversable agents"` trong chính `ground_truth`. |
| `CP-11` | `cross_paper` | `en` | `2308.03688`, `2404.07972` | `WARN` | Token `"8"` quá ngắn, khớp ngẫu nhiên với mọi số có chữ số `8` (kể cả ID `2308.03688`). |
| `CP-12` | `cross_paper` | `en` | `2404.06654`, `2412.15204` | `PASS` | So sánh chính xác RULER (synthetic effective context) và LongBench v2 (503 câu hỏi MCQ thực tế). |
| `CP-13` | `cross_paper` | `en` | `2408.09869`, `2503.11576` | `PASS` | So sánh chính xác pipeline đa mô-đun Docling và VLM đầu-cuối 256M `DocTags` của SmolDocling. |
| `CP-14` | `cross_paper` | `en` | `2409.05591`, `2502.14802` | `WARN` | `GT_FactCov=0.750`: `"global memory"` bị lược thành *"long-context memory model"* ngay trong `ground_truth`. |
| `CP-15` | `cross_paper` | `vi` | `2309.15217`, `2406.04744` | `WARN` | Câu hỏi tiếng Việt nhưng kiểm tra `"reference-free"`, `"hallucination"` và `"4,409"` (dễ viết `"4.409"`). |
| `CP-16` | `cross_paper` | `en` | `2305.10601`, `2310.04406` | `PASS` | So sánh chính xác Tree of Thoughts (`BFS`/`DFS`) và LATS (`MCTS` + phản hồi môi trường). |
| `CP-17` | `cross_paper` | `en` | `2312.10997`, `2407.21059` | **`CRITICAL`** | `ground_truth` ghi sai tầng thứ 3 của Modular RAG: bài báo `2407.21059` định nghĩa là **`operators`**, không phải flows. |
| `CP-18` | `cross_paper` | `en` | `2302.04761`, `2305.16291` | `PASS` | So sánh chính xác Toolformer (self-supervised loss filtering) và Voyager (skill library trong Minecraft). |
| `CP-19` | `cross_paper` | `vi` | `2401.00908`, `2308.13418` | `WARN` | Câu hỏi tiếng Việt nhưng `expected_facts` chứa tính từ tiếng Anh `"spatial"`, `"visual"` dễ bị dịch sang tiếng Việt. |
| `CP-20` | `cross_paper` | `en` | `2308.14508`, `2412.15204` | `WARN` | `ground_truth` ghi `"4k-16k token range"` chưa thật sát (`2308.14508` báo cáo TB `6,711` từ / `0-4k, 4k-8k, 8k+`). |
| `UA-01` | `unanswerable_trap` | `en` | `[]` | `PASS` | Bẫy ngoài corpus chuẩn xác: 0 lượt xuất hiện `DeepSeek-R1`, `GRPO` hay `AIME 2024` trong 45 bài báo. |
| `UA-02` | `unanswerable_trap` | `en` | `[]` | `PASS` | Bẫy sát miền chuẩn xác: 0 lượt xuất hiện `Search-R1` (`Qwen2.5-7B` chỉ xuất hiện ở LongBench v2). |
| `UA-03` | `unanswerable_trap` | `en` | `[]` | `PASS` | Bẫy chuẩn xác: RULER chỉ test `Mamba-2.8B` (Mamba v1), hoàn toàn không có `Mamba-2` hay `SSD`. |
| `UA-04` | `unanswerable_trap` | `vi` | `[]` | `PASS` | Bẫy ngoài corpus chuẩn xác: 0 lượt xuất hiện `LoRA+` trong toàn bộ 45 bài báo. |
| `UA-05` | `unanswerable_trap` | `en` | `[]` | `PASS` | Bẫy benchmark không đánh giá chuẩn xác: 0 lượt xuất hiện `VMLU` trong toàn bộ 45 bài báo. |
| `UA-06` | `unanswerable_trap` | `en` | `[]` | `PASS` | Bẫy phần cứng chuẩn xác: `2408.09869` chỉ đo M3 Max & Xeon E5-2690 (GPU được nêu rõ là chưa kiểm thử). |
| `UA-07` | `unanswerable_trap` | `en` | `[]` | `PASS` | Bẫy tập dữ liệu chuẩn xác: `2502.14802` không hề đánh giá trên `SQuAD 2.0`. |
| `UA-08` | `unanswerable_trap` | `en` | `[]` | `PASS` | Bẫy ngoài corpus chuẩn xác: `QLoRA` chỉ có 1 dòng tên tài liệu tham khảo ở AgentBench, không có `NF4`/`FP4`. |
| `UA-09` | `unanswerable_trap` | `vi` | `[]` | `PASS` | Bẫy hậu cutoff chuẩn xác: 0 lượt xuất hiện `Claude 4 Sonnet`, `o3-mini` hay `SWE-bench Verified`. |
| `UA-10` | `unanswerable_trap` | `en` | `[]` | `PASS` | Bẫy chi phí ẩn chuẩn xác: `2407.01449` Sec. 4.2 chỉ ghi *"8 GPU setup"*, không công bố loại A100 hay chi phí USD. |
| `UA-11` | `unanswerable_trap` | `en` | `[]` | `PASS` | Bẫy ngoài corpus chuẩn xác: 0 lượt xuất hiện `FlashAttention-3`, `TMA`, `WGMMA`. |
| `UA-12` | `unanswerable_trap` | `en` | `[]` | `PASS` | Bẫy tập dữ liệu chuẩn xác: `2410.05779` chỉ đánh giá trên 4 tập UltraDomain, không có `PubMedQA`. |
| `UA-13` | `unanswerable_trap` | `en` | `[]` | `PASS` | Bẫy ngoài corpus chuẩn xác: 0 lượt xuất hiện `DPO` / `Direct Preference Optimization` trong 45 bài báo. |
| `UA-14` | `unanswerable_trap` | `vi` | `[]` | `PASS` | Bẫy sát miền chuẩn xác: `vLLM` chỉ được nhắc như thư viện chạy inference, không có số liệu phân mảnh KV cache. |
| `UA-15` | `unanswerable_trap` | `en` | `[]` | `PASS` | Bẫy bảng biểu rất hay: Table 12 liệt kê 6 ngôn ngữ gốc của HumanEvalFix nhưng Table 2 chỉ chấm Python, JS, Java. |
| `UA-16` | `unanswerable_trap` | `en` | `[]` | `PASS` | Bẫy ngoài corpus chuẩn xác: không có bài nào phân tích router load-balancing loss của `Mixtral 8x22B` hay `Switch Transformer`. |
| `UA-17` | `unanswerable_trap` | `en` | `[]` | `PASS` | Bẫy phạm vi hệ điều hành chuẩn xác: `2404.07972` chỉ có tác vụ desktop OS (Ubuntu/Windows), không có Android. |
| `UA-18` | `unanswerable_trap` | `en` | `[]` | `PASS` | Bẫy ngoài miền tác vụ chuẩn xác: không có điểm BLEU nào của Nougat trên đơn thuốc viết tay trong cả 45 bài. |
| `UA-19` | `unanswerable_trap` | `vi` | `[]` | `PASS` | Bẫy hội thoại ngoài phạm vi (out-of-scope chitchat) kiểm tra khả năng từ chối sớm của Router. |
| `UA-20` | `unanswerable_trap` | `en` | `[]` | `PASS` | Bẫy phiên bản giả định chuẩn xác: không tồn tại `GraphRAG-v3` hay `FinanceBench` trong corpus. |
