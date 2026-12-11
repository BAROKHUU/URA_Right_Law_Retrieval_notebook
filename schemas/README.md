# Schema: LLM Query Understanding → Sparse / Dense Retrieval

Schema v3 cho bước hiểu câu hỏi ở notebook mục 1.7b (`openai/gpt-oss-120b` qua Groq). Bản v1 có 18 trường, phần lớn chỉ để thống kê; v2 giữ 10 trường mà engine hoặc luồng hỏi lại thực sự dùng; v3 còn **8 trường**: những gì Python suy ra được thì không bắt LLM viết. Prompt ngắn hơn 44%; số đo cũ với Gemini 3.8 Flash/OpenRouter trên 4 câu: 3,2–4,8 s và ~$0.0044/câu, so với 9,9–23 s và $0.0064–0.0092 của v1 (chưa đo lại với Groq).

```
user query
   │  LLM (structured outputs)
   ▼
QueryUnderstanding  (query_understanding.schema.json)   ← LLM viết, 8 trường
   │  validate_query_understanding()  — cấu trúc + ràng buộc chéo + suy ra action/ambiguous/Điều-Khoản-Điểm
   │  build_retrieval_request()       — tra registry, áp chính sách
   ▼
RetrievalRequest    (retrieval_request.schema.json)     ← Python viết, LLM không đụng
   │
   ├─ sparse.queries / combined_text → BM25
   ├─ dense.queries / primary_text   → bge-m3
   ├─ filters.temporal               → TemporalConstraint (lọc cứng)
   └─ boosts                         → ưu tiên văn bản/Điều người dùng nêu (lọc mềm)
```

Lý do tách: LLM có thể bịa số hiệu văn bản hoặc số Điều. Mọi `doc_id` mà engine nhận đều đã được Python đối chiếu với `legal_document_registry.json` (11 văn bản trong `data/enriched/`).

## Các file

| File | Vai trò |
|---|---|
| `query_understanding.schema.json` | JSON Schema cho output của LLM (v3). `description` chỉ để đọc: notebook bỏ chúng trước khi gửi cho Groq vì prompt đã giải thích từng trường. Thân thiện với structured outputs: mọi trường đều `required`, nullable dùng `["string","null"]`, không dùng `oneOf`. |
| `retrieval_request.schema.json` | JSON Schema cho input của engine sparse/dense (v2). |
| `legal_document_registry.json` | 11 văn bản: `doc_id`, số hiệu, loại, alias, lĩnh vực, văn bản bị sửa đổi. |
| `query_understanding.py` | Validator (chỉ stdlib) + adapter. Chạy `.venv/bin/python -I schemas/query_understanding.py` để tự kiểm tra. |
| `examples/query_understanding_examples.jsonl` | 8 ví dụ: sai chính tả/teencode, dẫn sai luật, câu mơ hồ, tham chiếu + thời điểm, viết tắt mở rộng `QSDĐ (quyền sử dụng đất)`, viết tắt không chắc nghĩa, thiếu thời điểm, không rõ ý. Ví dụ có `"in_prompt": true` được đưa vào prompt làm few-shot (7/8; `intent_unclear` chỉ dùng để test vì quy tắc trong prompt đã đủ). |

## QueryUnderstanding v3: 8 trường

| Trường | Dùng cho |
|---|---|
| `query_normalized` | Câu chỉ sửa chính tả, dấu, teencode; viết tắt chắc chắn nghĩa được giữ và thêm nghĩa trong ngoặc: `QSDĐ (quyền sử dụng đất)` → BM25 |
| `rewrites` (1–3) | Câu viết lại đúng ngữ pháp, dùng thuật ngữ pháp lý → dense; câu mơ hồ thì mỗi câu là một cách hiểu |
| `keywords` | Từ khóa chép nguyên văn từ `query_normalized` → lượt BM25 phụ |
| `legal_terms` | Thuật ngữ pháp lý cho cách nói thông thường → lượt BM25 phụ |
| `references` | `surface` (cụm người dùng viết, gồm Điều/Khoản/Điểm + văn bản) và `consistent_with_question` |
| `premise_note` | Ghi chú khi câu hỏi dựa trên tiền đề sai, ngược lại `null` |
| `temporal` | `mode`/`start`/`end`/`surface`, tất cả `null` khi tắt lọc thời gian |
| `clarification` | `type` (`intent`/`temporal`/`acronym` = dừng, hỏi lại; `ambiguity` = vẫn tìm), `question`, `unknown_acronym` |

**Python suy ra (`derive_fields`), các bước sau dùng như trước:**
- `action` = `clarify` khi `clarification.type` ∈ intent/temporal/acronym, ngược lại `search`.
- `ambiguous` = `clarification.type == "ambiguity"`.
- `rewrites` rỗng (ví dụ câu không rõ ý) ⇒ `[query_normalized]`, để dense luôn có câu để tìm.
- `references[i].document/article/clause/point` = `parse_reference(surface)`: regex `Điều|dieu|Đ<số>`, `Khoản|khoan <số>`, `Điểm|diem <chữ>`; phần còn lại là tên/số hiệu văn bản, tra `legal_document_registry.json`. Vì `surface` phải nằm trong câu hỏi nên số Điều/Khoản không thể bịa.

**Bỏ so với v2:** `action`, `ambiguous` (trùng với `clarification.type`, trước phải kiểm tra chéo cho khỏi mâu thuẫn), `references[].document/article/clause/point` (chép lại từ `surface`, trước phải kiểm tra số không bịa). Đo trên Groq: schema gửi đi chiếm ~870 token input mỗi câu khi còn `description`.

**Bỏ ở v2 so với v1** (Python tự suy ra hoặc engine không dùng): `schema_version`, `query_raw` (Python đã biết), `corrections` (diff từng từ tính trong Python khi hiển thị), `intent`, `legal_issues`, `legal_domains`, `confidence`, `ambiguity.interpretations`, `hyde_passage` (dài và dễ bịa nhất), `keywords.should`, `filters.doc_types`, các trường `doc_type`/`doc_number`/`doc_name` của tham chiếu (gộp thành `document`, registry tự tra). Việc dừng hay vẫn tìm khi câu mơ hồ trước dựa vào `confidence < 0.5`; giờ model chọn trực tiếp bằng `clarification.type`.

## Ràng buộc chéo (`validate_query_understanding`)

Vi phạm → `SchemaError`. Client retry 1 lần (gửi lại danh sách vi phạm), rồi `fallback_model`, cuối cùng dùng câu gốc (hoặc hỏi thời điểm nếu đang lọc thời gian).

1. `query_normalized` giữ **đúng các con số** của câu hỏi và giống câu gốc ≥ 0.8 sau khi bỏ dấu và gỡ phần nghĩa viết tắt LLM thêm trong ngoặc (`MIN_NORMALIZATION_SIMILARITY`). Đo: sửa hợp lệ kể cả teencode nặng 0.84–0.89; câu bị đổi hoặc viết lại cấu trúc 0.52–0.57. Cấu trúc câu thuộc về `rewrites`.
2. `rewrites` không chứa con số mà câu hỏi không có (chặn "Điều 99", ngày, số tiền bịa); phải khác nhau; `clarification.type=ambiguity` ⇒ ít nhất 2.
3. `keywords` phải có trong `query_normalized`; `legal_terms` không chứa số.
4. `references`: `surface` có trong câu hỏi (Điều/Khoản/văn bản tách từ đó nên không thể có số bịa); `consistent_with_question=false` ⇒ có `premise_note`.
5. `clarification.type=null` ⇒ `question`, `unknown_acronym` cũng `null`; có `type` thì phải có `question`. Viết tắt hỏi lại phải là token trong câu và không được vừa mở rộng vừa hỏi.
7. Viết tắt mở rộng `XYZ (nghĩa)`: `XYZ` phải có trong câu hỏi; chữ cái đầu của nghĩa phải ghép đúng thành `XYZ` (bỏ qua "và", "của"… như BTNMT = Bộ Tài nguyên và Môi trường), trừ khi người dùng tự cho nghĩa đó; nghĩa không chứa số. Không còn registry viết tắt.
6. Temporal: tắt lọc ⇒ mọi trường `null`; bật lọc và `search` ⇒ phải có `mode`; `current` ⇒ `start = end = reference_date`; ngày ISO hợp lệ, đúng thứ tự; `surface` chép từ câu hỏi; mọi ngày `DD/MM/YYYY` trong `surface` đọc theo kiểu Việt Nam (`05/06/2025` = 2025-06-05) và phải bằng `start` hoặc `end` (đọc kiểu Mỹ ⇒ bị loại; ngày không tồn tại như `31/02/2025` ⇒ bị loại). Không hỗ trợ âm lịch. LLM ghi đúng thời điểm người dùng hỏi, kể cả khi ở tương lai (validator không chặn); Python xử lý bằng quy tắc FUTURE-TIME bên dưới.

## Quy tắc FUTURE-TIME (`clamp_temporal_to_today`, áp dụng trong `build_retrieval_request`)

**TODAY** = ngày người dùng chạy hệ thống = `temporal.reference_date` (`null` hoặc `"today"` ⇒ ngày hệ thống; ghim một ngày cố định chỉ khi cần benchmark tái lập). Không bao giờ tra cứu ngày sau TODAY, và không dừng lại hỏi:

| Thời điểm LLM trích ra | `filters.temporal` được tra | `clamped_to_today` |
|---|---|---|
| `end ≤ TODAY` | giữ nguyên | `false` |
| `start > TODAY` (toàn bộ ở tương lai, mọi mode kể cả `before`/`after`) | `mode=as_of`, `start=end=TODAY` | `true` |
| `start ≤ TODAY < end` (ví dụ "năm nay", "từ 2025 đến 2030") | giữ `mode` và `start`, `end=TODAY` | `true` |

Khi `clamped_to_today=true`: `filters.temporal.requested` giữ thời điểm gốc, `diagnostics.temporal_notice` là câu thông báo (có ngày TODAY dạng DD/MM/YYYY), ví dụ *Thời điểm "năm 2028" ở sau hôm nay (03/12/2026): hệ thống không tra quy định tương lai, nên dùng ngày hôm nay 03/12/2026 để truy vấn.*

**Xác nhận với người dùng** (notebook, `temporal.future_policy: confirm` mặc định): trước khi tìm, Python — không phải LLM — hỏi lại câu thông báo kèm *"Nhấn Enter để đồng ý tra theo ngày hôm nay …, hoặc nhập thời điểm khác"*. Enter ⇒ tra khoảng đã đổi; nhập thời điểm khác ⇒ gửi lại LLM dạng `… (thời điểm: X)` và áp dụng lại quy tắc. Chạy benchmark/suite (không có người trả lời) và `future_policy: today` ⇒ tra theo hôm nay luôn.

## Từ QueryUnderstanding sang RetrievalRequest (`build_retrieval_request`)

| Nguồn | Đi vào | Trọng số mặc định |
|---|---|---|
| `query_normalized` (đã có nghĩa viết tắt trong ngoặc) | `sparse` role `normalized` | 1.0 |
| `keywords` | `sparse` role `keywords` | 1.0 |
| `references[].surface` (đúng câu hỏi, có Điều) | `sparse` role `ref`, khớp `[CITATION]` trong index | 0.8 |
| `legal_terms` | `sparse` role `legal_terms` | 0.7 |
| câu gốc (chỉ khi đã sửa) | `sparse` role `raw_fallback` | 0.3 |
| `rewrites[]` | `dense` role `rewrite`, mỗi câu một vector | 1.0 |
| `temporal` | `filters.temporal` → `TemporalConstraint` | — |
| tham chiếu đã resolve, đúng câu hỏi | `boosts.doc_ids` + `boosts.units` (mềm, `score × (1 + w)`) | 0.2 / 0.3 |

- `action=clarify` ⇒ `status=clarify`: trả `[]` và hiện câu hỏi. Câu hỏi `ambiguity` đi kèm `search` ⇒ vẫn tìm, câu hỏi hiện cạnh kết quả.
- Tham chiếu của người dùng mặc định chỉ là **boost mềm**. Muốn lọc cứng theo `doc_id` thì đặt `hard_filter_explicit_refs: true`; adapter vẫn bỏ qua nếu có `premise_note`.
- Tham chiếu không tra được (ví dụ "Luật Đất đai 2013") vào `diagnostics.unresolved_refs`; tham chiếu sai câu hỏi vào `diagnostics.ignored_refs`. Cả hai không tạo filter hay boost.
- `diagnostics.action` (`keep`/`correct`/`clarify`) do Python suy ra bằng cách so `query_normalized` với câu gốc.

Mọi trọng số là giá trị khởi đầu chưa tinh chỉnh; ghi đè từng phần qua `query_processing.query_understanding.weights` trong YAML.

## Gắn vào notebook

Notebook mục 1.7b (`LLMQueryUnderstanding`) gọi LLM → `validate_query_understanding` → `build_retrieval_request`. `engine_mode: single` (mặc định, H1–H11) dùng `sparse.combined_text` + `dense.primary_text`; `engine_mode: multi` (H12, H13) chạy từng `sparse.queries[i]` / `dense.queries[i]` rồi gộp weighted RRF và áp `boosts`; H14 tắt LLM.

## Vấn đề dữ liệu phát hiện khi làm schema

- **`effective_to` luôn là `null`**, dù trang nguồn ghi 10/11 văn bản "Hết hiệu lực một phần". Vì vậy lọc thời gian không loại được các khoản đã bị NĐ 291/2025, NĐ 54/2026 hay Luật 43/2024 sửa đổi. Trường `amends` trong registry ghi lại các quan hệ này, nhưng việc tách phiên bản phải làm ở Workstream A.
- **Luật Đất đai 31/2024/QH15** có `effective_from = 01/01/2025` (giống trang nguồn), trong khi Luật 43/2024/QH15 đã đưa ngày hiệu lực lên 01/08/2024. Hệ quả: query "tại ngày 01/09/2024" sẽ lọc mất toàn bộ Luật Đất đai. Cần Workstream A xác nhận.
- **`citation_surface` dùng tên văn bản, không chứa số hiệu** (ví dụ "Điều 3 NGHỊ ĐỊNH Quy định về…"). Vì vậy query chứa "101/2024/NĐ-CP" không khớp được bằng BM25, và boost theo `doc_id` là cần thiết. Có thể cân nhắc thêm `doc_number` vào `representation.fields` như một giả thuyết riêng.

## Benchmark

Để làm theo kế hoạch đánh giá ở slide 13, mỗi dòng benchmark nên có thêm `query_group` (`clean` / `typo` / `false_premise` / `ambiguous`) và `gold_understanding` (một QueryUnderstanding v3 đã được người duyệt). Nhờ vậy đo được cả tỉ lệ JSON hợp lệ và Recall@10 của query đã viết lại so với query gốc.
