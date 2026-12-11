# Ghi chú phiên làm việc: Legal Retrieval (workstream B)

Thời gian: 30/11 → 03/12/2026. Notebook chính: `legal_retrieval_experiments.ipynb`; phần LLM nằm trong `schemas/`.
Commit gần nhất: `d10fafe 3-12-2026: temporal schema updated`. Các thay đổi sau commit này (DD/MM/YYYY, `per_query` gọn,
làm sạch câu BM25, log từng lượt hỏi–đáp) **chưa commit**.

## 1. Retrieval luôn dùng tiếng Việt có dấu
- Bỏ tuỳ chọn bỏ dấu khỏi luồng retrieval: BM25 và dense đều dùng văn bản có dấu (chỉ chuẩn hoá NFC + khoảng trắng).
  LLM lo việc khôi phục dấu cho câu hỏi.
- `fold_vietnamese_for_sparse: false` ghi rõ trong `configs/base.yaml`. Đặt `true` thì `validate_config` báo lỗi.
  **Giữ lại** check này vì sẽ dùng sau. `lowercase_for_sparse` vẫn là tuỳ chọn (mặc định `false`).
- `fold_vietnamese()` chỉ còn dùng để so sánh mềm (validator, hiển thị diff), không dùng cho index hay query.

## 2. Quan sát LLM điền schema
- `show_llm_schema_fill()` in 5 phần: ① input gửi LLM, ② các lần bị validator loại (output gốc + lý do),
  ③ 8 trường LLM điền, ④ trường Python tự thêm, ⑤ thứ thực sự dùng để tìm.
  ⑤ chỉ in chế độ engine đang dùng (single cho H1–H11, multi cho H12/H13) và câu BM25 đã làm sạch.
- Bật/tắt ở mục 0: `SHOW_LLM_SCHEMA`, `LLM_SCHEMA_LOG = "artifacts/llm_schema_fill.txt"` (`None` = không ghi file).
- Cell nhập câu hỏi (mục 4) in và ghi log **từng lượt** hỏi–đáp (`>>> Hệ thống hỏi / >>> Người dùng`).
- `.vscode/settings.json`: output dài hiện thành khung cuộn (VS Code mặc định chỉ hiện 30 dòng).

## 3. Thời gian (lọc theo hiệu lực, H10/H11)
- **TODAY = ngày người dùng chạy hệ thống**: `temporal.reference_date: null` trong mọi config.
  Ghim một ngày cố định chỉ khi cần benchmark tái lập.
- **Quy tắc FUTURE-TIME** (`clamp_temporal_to_today` trong `schemas/query_understanding.py`):
  thời điểm hoàn toàn ở tương lai → tra theo hôm nay; khoảng thời gian kéo dài qua hôm nay → cắt đến hôm nay.
  LLM vẫn ghi đúng thời điểm người dùng hỏi; việc đổi do Python làm.
  Định nghĩa trong `schemas/retrieval_request.schema.json` (`filters.temporal.today / clamped_to_today / requested`,
  `diagnostics.temporal_notice`).
- **Xác nhận** (`temporal.future_policy: confirm`, mặc định): Python (không phải LLM) hỏi lại. Enter = dùng ngày hôm nay;
  nhập thời điểm khác thì hỏi lại LLM. `future_policy: today` bỏ bước hỏi. Chạy benchmark/suite luôn dùng hôm nay.
- Câu trả lời về thời điểm được gắn nhãn `(thời điểm: X)` (nhãn cũ bị thay, không cộng dồn). Năm đứng một mình
  "2025" = năm 2025. Nhãn này bị bỏ khỏi câu BM25.
- **Ngày luôn theo kiểu Việt Nam DD/MM/YYYY**: có trong prompt, và validator đối chiếu mọi ngày trong `temporal.surface`
  với `start`/`end` (đọc kiểu Mỹ hoặc ngày không tồn tại ⇒ bị loại). **Không hỗ trợ âm lịch** (quyết định của bạn).

## 3b. Xác nhận ý người dùng (cell mục 4, 03/12/2026)
- Lượt đầu **luôn** hỏi `Có phải bạn muốn hỏi: "<query_normalized>"? (Nhấn Enter nếu đúng, hoặc gõ lại câu hỏi)`.
  Câu này do **Python ghép** từ `query_normalized`, không do LLM viết, nên schema, prompt và cache không đổi.
  Enter = đúng ý; gõ câu khác = bắt đầu lại từ đầu.
- Sau khi xác nhận mới hỏi tiếp: thiếu thời điểm, thời điểm tương lai (Enter = hôm nay, hoặc nhập ngày khác), câu mơ hồ.
- Trường hợp LLM không hiểu ý (`intent`) hoặc gặp viết tắt lạ (`acronym`): hỏi câu của LLM trước, rồi mới xác nhận.
- Chỉ áp dụng ở cell hỏi–đáp. Chạy batch/suite không hỏi xác nhận.
- Câu thiếu thời điểm trên H10/H11: **chọn (a) hỏi lại** (không mặc định hôm nay).

## 4. Lưu trữ (3 nơi, mỗi nơi một mục đích)
| Nơi | Mục đích | Nội dung |
|---|---|---|
| `artifacts/llm_cache/query_understanding.jsonl` | Không gọi lại Groq; mọi hypothesis dùng cùng một output LLM | Chỉ output hợp lệ. Key = prompt + model + câu hỏi (khớp chính xác) + lọc thời gian + hôm nay |
| `artifacts/runs/<H>/<run>/per_query.jsonl` | Phân tích kết quả thí nghiệm | Kết quả cuối + `rejected_attempts` + `total_tokens` (không lưu các lần sửa) |
| `artifacts/llm_schema_fill.txt` | Trace thủ công | Toàn bộ ①–⑤. Chạy batch chỉ ghi các câu có lần bị loại |
| `artifacts/retrieval_requests/<thời gian>_<câu hỏi>.json` | Input của engine, chỉ lượt cuối của mỗi câu hỏi ở mục 4 | `{query, created_at, retrieval_request}`; `retrieval_request` khớp `retrieval_request.schema.json`. Tắt: `RETRIEVAL_REQUEST_DIR = None` |

## 5. Dọn code
- Xoá các check trùng với `validate_config` hoặc validator LLM (assert kiểu dữ liệu, `else: raise` cho
  fusion/dedupe/match_by, check `_windows`, check trùng trong `temporal_constraint_from_model`).
  Check `RetrievalRequest` theo schema chuyển từ mỗi query sang cell test và `_self_test`.
- Xoá khỏi notebook: cell demo H12/H13 (`QU_QUERIES`, trùng few-shot), mục 8 (giải thích giữ dấu), mục 9 (ghi chú cũ).
  **Giữ** mục 5–7 (chạy/chấm điểm/so sánh hypothesis) cho khi có benchmark thật.
- Sửa bug: `gate["status"]` bị dính vào comment nên không được lưu.

- `retrieval-request-v4` (03/12/2026): bỏ 4 trường không ai đọc trong `diagnostics`: `warnings`, `premise_note`,
  `ambiguous`, `acronym_expansions` (hai trường giữa chép lại từ output LLM). Run cũ trong `artifacts/runs` vẫn là v3.

- Cụm thời gian (`temporal.surface`) bị bỏ khỏi mọi câu BM25 (`drop_time_phrase`; so khớp không dấu, `01`=`1`,
  bỏ qua năm/ngày/tháng). Thời điểm chỉ dùng làm bộ lọc. Dense (rewrites) vẫn giữ.
- Tóm tắt luồng ①→②→③ kèm ví dụ: `schemas/llm_to_retrieval.md`.

## 6. Những điều đã làm rõ (không đổi code)
- 7 ví dụ few-shot nằm trong `schemas/examples/query_understanding_examples.jsonl` (`in_prompt: true`). Đây là mẫu minh hoạ,
  không phải giới hạn những gì hệ thống xử lý được. Chưa có ví dụ cho before/after/between, thời điểm tương lai,
  nhiều tham chiếu.
- Cell offline checks dùng transport giả (không có model nào trả lời) để test validator, fallback và chuyển account.
- Hypothesis được kiểm tra bằng: `validate_hypothesis_changes` (chỉ đổi đúng biến đã khai báo) → metrics → Δ so với baseline.
- 3 API key Groq dùng **cùng** gpt-oss-120b; `fallback_model: None` (chưa đo chất lượng model nhỏ hơn).
- Semantic cache (dùng lại kết quả của câu "gần giống"): **không khuyên** cho pháp luật (Điều 3 / Điều 30, năm,
  phủ định, thuê / thuế). Nếu làm, đi theo thứ tự: chuẩn hoá key → semantic cache có validator → đo trước.

## 7. Việc còn mở
- **Benchmark thật** (hiện mới 1 câu ⇒ chỉ số chưa có ý nghĩa). H10/H11 = 0 vì câu duy nhất không có thời điểm.
- ~~Câu thiếu thời điểm trên H10/H11~~: đã chọn (a) hỏi lại (xem 3b).
- Chưa giới hạn số lần hỏi lại. Bạn đã chọn Enter = đồng ý (kèm chú thích trong câu hỏi).
- ~~`raw_fallback`~~: đã bỏ (11/12/2026). BM25 không tìm thêm bằng câu gốc không dấu nữa.
- Đo chất lượng LLM trên bộ câu mới (không trùng few-shot); cân nhắc quy tắc cho "đầu năm / cuối năm".
- Đề xuất chưa làm: kiểm định thống kê (paired bootstrap), cảnh báo so với run cũ (H2–H5 đang là run cũ),
  cell benchmark nên `assert` khi thiếu đáp án, log transcript đầy đủ (kể cả lượt sửa lỗi gửi LLM).
- Chưa chạy lại suite H1–H14 sau tất cả thay đổi.

## 8. Lưu ý khi tiếp tục
- VS Code đang mở notebook: **Revert/reload file** trước khi chạy, nếu không bản cũ trong editor sẽ ghi đè.
- Prompt đã đổi nhiều lần nên cache cũ không dùng lại được: lần chạy đầu sẽ gọi Groq lại cho từng câu.
- Kiểm tra nhanh: `.venv/bin/python -I schemas/query_understanding.py` (self-test), rồi chạy notebook mục 0–4
  (unit check + offline checks).
