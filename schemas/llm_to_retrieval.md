# User's input to Retrieval engine
date: $3^{rd}$ December 2026
```
Câu hỏi ── input──▶ LLM ── QueryUnderstanding──▶ Python (validator, registry, quy tắc thời gian) ── RetrievalRequest──▶ Retrieval Engine
```

| Step | Schema | Executor |
|---|---|---|
| Input LLM | `{"query", "temporal_filtering_enabled", "reference_date"}` + system prompt (quy tắc + 7 few-shot) | Python |
| Output LLM | [`query_understanding.schema.json`](query_understanding.schema.json) (v3, 8 fields) | LLM |
| Input engine | [`retrieval_request.schema.json`](retrieval_request.schema.json) (v4) | Python: `build_retrieval_request()` |

## ② Output LLM: 8 Fields

| Fields | Target |
|---|---|
| `query_normalized` | Câu chỉ sửa chính tả, dấu, teencode → BM25, câu xác nhận ý |
| `rewrites` (0–3) | Câu viết lại bằng thuật ngữ pháp lý → dense (mỗi cách hiểu một câu) |
| `keywords`, `legal_terms` | Lượt BM25 phụ |
| `references` | Đoạn trích dẫn người dùng viết (`surface`) + có đúng tiền đề không |
| `premise_note` | Ghi chú khi dẫn sai luật |
| `temporal` | `mode/start/end/surface`, ghi đúng như người dùng hỏi |
| `clarification` | `intent/temporal/acronym` = dừng, hỏi lại; `ambiguity` = vẫn tìm |

## ③ Input engine

| Phần | Nội dung |
|---|---|
| `status`, `clarification` | `search` hoặc `clarify` (không tìm, hỏi lại) |
| `sparse.queries[]` / `combined_text` | Câu cho BM25, ở hai dạng: tách thành nhiều lượt tìm có trọng số rồi gộp kết quả / gộp tất cả thành một câu, tìm một lần |
| `dense.queries[]` / `primary_text` | Câu cho dense, ở hai dạng: mỗi rewrite một lượt tìm / chỉ dùng rewrite đầu tiên |
| `filters.temporal` | Lọc cứng theo ngày có hiệu lực; thời điểm sau hôm nay đã được dời về hôm nay |
| `boosts` | Ưu tiên văn bản / Điều-Khoản người dùng trích (không loại kết quả) |
| `diagnostics` | `action`, tham chiếu không tra được / bị bỏ, thông báo thời điểm |

Có hai dạng cho BM25 và dense vì hệ thống đang thử nghiệm nhiều cách tìm kiếm. Mỗi cách chỉ đọc phần nó cần trong cùng một RetrievalRequest.

## Validator

LLM có thể bịa hoặc đổi ý câu hỏi. Trong pháp luật, chỉ cần "Điều 3" thành "Điều 30" hay "2024" thành "2025" là ra một điều luật khác. Vì vậy, mỗi lần LLM trả lời, Python kiểm tra output bằng `validate_query_understanding()` **trước khi tìm kiếm**. Validator không dùng AI. Nó so output với thứ chắc chắn đúng là **câu người dùng đã gõ**:

| Kiểm tra | Chặn được |
|---|---|
| Đúng schema: đủ trường, đúng kiểu, không thừa trường | JSON hỏng, thiếu hoặc thừa trường |
| `query_normalized` giữ đúng mọi con số và giống câu gốc ≥ 80% (so sau khi bỏ dấu) | Đổi số, đổi ý, viết lại cả câu |
| `keywords`, `references[].surface`, `temporal.surface` phải có trong câu gốc | Bịa từ khoá, trích dẫn, thời điểm |
| `rewrites` không có con số người dùng không viết | Bịa "Điều 99", ngày, số tiền |
| Nghĩa viết tắt khớp chữ cái; ngày đọc theo DD/MM/YYYY; các trường không mâu thuẫn nhau | "QSDĐ = quyền sở hữu nhà", đọc 05/06 thành 6/5 |

**Độ giống ≥ 80%:** Hệ thống so từng **ký tự** giữa câu gốc và `query_normalized`, dùng `difflib.SequenceMatcher` có sẵn trong Python:
1. Đưa hai câu về cùng dạng: chữ thường, bỏ dấu (`đ` → `d`), gộp khoảng trắng. Nghĩa viết tắt mà LLM thêm trong ngoặc, ví dụ `QSDĐ (quyền sử dụng đất)`, được bỏ ra trước khi so. Nhờ vậy, việc thêm dấu hay giải nghĩa viết tắt không bị tính là khác.
2. Tìm các đoạn ký tự giống nhau giữa hai câu. Độ giống = 2 × (số ký tự trùng) / (tổng số ký tự của hai câu), từ 0 đến 1.

Ví dụ:
- `mua dat` và `Mua đất` sau bước 1 đều thành `mua dat`, nên giống 100%.
- Sửa teencode (`kco` → `không`, `sd` → `sử dụng`) chỉ làm thay đổi vài ký tự, nên vẫn trên 80%.
- Viết lại cả câu thì phần lớn ký tự khác đi, nên dưới 80%.

Ngưỡng 0.8 chọn theo số đo: các câu sửa đúng, kể cả teencode nặng, đạt 0.84–0.89; các câu bị viết lại hoặc đổi ý chỉ đạt 0.52–0.57.

Bị loại thì danh sách lỗi được gửi lại cho LLM sửa (tối đa 2 lần mỗi model). Vẫn sai thì chuyển sang model dự phòng, cuối cùng dùng câu gốc hoặc hỏi lại thời điểm. Chỉ output đã qua validator mới được lưu vào cache.

Giới hạn: validator chỉ đảm bảo output **khớp với câu hỏi**, không đảm bảo LLM **hiểu đúng ý**. Vì vậy hệ thống luôn hỏi người dùng xác nhận ý trước.

## Ví dụ


```
Người dùng : toi muon mua dat kco giay to sd thi sao??**
Hệ thống   : Có phải bạn muốn hỏi: "Tôi muốn mua đất không có giấy tờ sử dụng thì sao"? (Nhấn Enter nếu đúng, …)
Người dùng : [Enter]
Hệ thống   : Bạn muốn tra cứu quy định … tại thời điểm nào?
Người dùng : 12-12-2028
Hệ thống   : Thời điểm "12-12-2028" ở sau hôm nay (03/12/2026) … Nhấn Enter để đồng ý tra theo ngày hôm nay …
Người dùng : [Enter]
```

**Input LLM.** Câu trả lời về thời điểm được Python gắn vào câu hỏi bằng nhãn `(thời điểm: X)`:
```json
{"query": "toi muon mua dat kco giay to sd thi sao??** (thời điểm: 12-12-2028)",
 "temporal_filtering_enabled": true, "reference_date": "2026-12-03"}
```

**Validator.** Lần trả lời đầu tiên của LLM bị loại:
```
query_normalized: "Tôi muốn mua đất không có giấy tờ sử dụng thì sao?"
✗ query_normalized must keep exactly the numbers of the query     ← câu gốc có 12, 12, 2028; câu này không có số nào
✗ query_normalized drifts from the query (similarity 0.68)         ← < 0.8
```
Hệ thống gửi 2 lỗi này lại cho LLM. Lần 2 LLM giữ đủ con số và qua validator:

**Output LLM (QueryUnderstanding).** Sửa teencode (`kco` → không, `sd` → sử dụng), viết 2 câu pháp lý cho dense, đọc `12-12-2028` theo kiểu Việt Nam và ghi **đúng ngày người dùng hỏi**, kể cả khi ở tương lai:
```json
{"query_normalized": "Tôi muốn mua đất không có giấy tờ sử dụng thì sao?? (thời điểm: 12-12-2028)",
 "rewrites": ["Hướng dẫn mua đất khi chưa có Giấy chứng nhận quyền sử dụng đất",
              "Quy trình và rủi ro khi mua đất chưa được cấp giấy tờ sử dụng"],
 "keywords": ["mua đất", "giấy tờ sử dụng"],
 "legal_terms": ["Giấy chứng nhận quyền sử dụng đất", "quyền sử dụng đất", "giao dịch mua bán đất"],
 "references": [], "premise_note": null,
 "temporal": {"mode": "as_of", "start": "2028-12-12", "end": "2028-12-12", "surface": "12-12-2028"},
 "clarification": {"type": null, "question": null, "unknown_acronym": null}}
```

**Input engine (RetrievalRequest), do Python tạo từ output trên:**
```json
{"status": "search", "clarification": null,
 "sparse": {"queries": [
    {"role": "normalized",   "weight": 1.0, "text": "Tôi muốn mua đất không có giấy tờ sử dụng thì sao"},
    {"role": "keywords",     "weight": 1.0, "text": "mua đất giấy tờ sử dụng"},
    {"role": "legal_terms",  "weight": 0.7, "text": "Giấy chứng nhận quyền sử dụng đất quyền sử dụng đất giao dịch mua bán đất"},
    {"role": "raw_fallback", "weight": 0.3, "text": "toi muon mua dat kco giay to sd thi sao"}],
   "combined_text": "Tôi muốn mua đất không có giấy tờ sử dụng thì sao Giấy chứng nhận quyền sử dụng đất quyền sử dụng đất giao dịch mua bán đất"},
 "dense": {"queries": [
    {"role": "rewrite", "weight": 1.0, "text": "Hướng dẫn mua đất khi chưa có Giấy chứng nhận quyền sử dụng đất"},
    {"role": "rewrite", "weight": 1.0, "text": "Quy trình và rủi ro khi mua đất chưa được cấp giấy tờ sử dụng"}],
   "primary_text": "Hướng dẫn mua đất khi chưa có Giấy chứng nhận quyền sử dụng đất"},
 "filters": {"metadata": {},
   "temporal": {"mode": "as_of", "start": "2026-12-03", "end": "2026-12-03", "today": "2026-12-03",
                "clamped_to_today": true,
                "requested": {"mode": "as_of", "start": "2028-12-12", "end": "2028-12-12"}}},
 "boosts": {"doc_ids": [], "units": []},
 "diagnostics": {"action": "correct", "unresolved_refs": [], "ignored_refs": [],
   "temporal_notice": "Thời điểm \"12-12-2028\" ở sau hôm nay (03/12/2026): hệ thống không tra quy định tương lai, nên dùng ngày hôm nay 03/12/2026 để truy vấn."}}
```

## Note

**Cache LLM dùng chung cho mọi cấu hình tìm kiếm.** Output hợp lệ của LLM được lưu lại, do đó:
- Chạy toàn bộ các cấu hình mà không tốn thêm lượt gọi LLM.
- Kết quả giữa các cấu hình khác nhau chỉ do cách tìm kiếm khác nhau, không phải do LLM trả lời khác nhau giữa các lần gọi.