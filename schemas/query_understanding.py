"""Query-understanding schema v3 (LLM output) -> retrieval request (sparse/dense input).

Standard library only, so it runs in the notebook venv without pydantic/jsonschema.

    qu  = validate_query_understanding(llm_json, query_raw=..., temporal_enabled=..., reference_date=...)
    req = build_retrieval_request(qu, DocumentRegistry.load(), query_raw=..., temporal_enabled=...,
                                  today=reference_date)   # dates after today -> today

The LLM only writes QueryUnderstanding (8 fields). Whatever Python can derive is not asked of
the model (fewer tokens, fewer ways to be inconsistent): validate_query_understanding() adds
`action` and `ambiguous` (from clarification.type), `rewrites` when empty (= query_normalized),
and each reference's `document`, `article`,
`clause`, `point` (parsed from its surface). RetrievalRequest is built here, so every document
id the engine receives has been checked against the corpus registry.

Self-test:  .venv/bin/python -I schemas/query_understanding.py
"""
from __future__ import annotations

import json
import re
import unicodedata
from copy import deepcopy
from dataclasses import dataclass
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

SCHEMA_DIR = Path(__file__).resolve().parent
QU_SCHEMA_PATH = SCHEMA_DIR / "query_understanding.schema.json"
RR_SCHEMA_PATH = SCHEMA_DIR / "retrieval_request.schema.json"
REGISTRY_PATH = SCHEMA_DIR / "legal_document_registry.json"
EXAMPLES_PATH = SCHEMA_DIR / "examples" / "query_understanding_examples.jsonl"

# Starting values, not tuned. Treat each as an experiment variable (like fusion.*).
DEFAULT_WEIGHTS = {
    "sparse": {"normalized": 1.0, "keywords": 1.0, "ref": 0.8, "legal_terms": 0.7, "raw_fallback": 0.3},
    "dense": {"rewrite": 1.0},
    "boost": {"explicit_ref_doc": 0.2, "explicit_ref_unit": 0.3},
}
# query_normalized may only fix spelling: its accent-folded form must stay this close to the query.
# Measured: valid fixes with heavy chat shorthand ("lm HD ... dc ko", "ntn", "dk ... j") score 0.84-0.89;
# a different question or a restructured sentence (which belongs in rewrites) scores 0.52-0.57.
MIN_NORMALIZATION_SIMILARITY = 0.8


class SchemaError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


# --------------------------------------------------------------------------- text
def fold(text: str) -> str:
    """Casefold + strip Vietnamese diacritics (đ -> d) for tolerant comparisons."""
    text = unicodedata.normalize("NFD", unicodedata.normalize("NFC", text).casefold())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", text.replace("đ", "d")).strip()


def _contains(haystack: str, needle: str) -> bool:
    return fold(needle) in fold(haystack)


def _contains_phrase(text: str, phrase: str) -> bool:
    # Whole-phrase match, same rule as the notebook's _contains_legal_alias.
    parts = [re.escape(p) for p in phrase.split()]
    pattern = r"(?<!\w)" + r"\s+".join(parts) + r"(?!\w)"
    return re.search(pattern, unicodedata.normalize("NFC", text), flags=re.IGNORECASE) is not None


def _numbers(text: str | None) -> list[int]:
    """Every number in the text as an int (so '01' == '1'), sorted: a multiset."""
    return sorted(int(n) for n in re.findall(r"\d+", text or ""))


def _iso(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


# Vietnamese dates are always day/month/year: "05/06/2025" = 5 June 2025 (never US month/day).
_VN_DATE = re.compile(r"(?<!\d)(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})(?!\d)")


def vn_dates(text: str) -> list[tuple[str, date | None]]:
    """Every DD/MM/YYYY (also with '-' or '.') in text -> (as written, date or None if invalid)."""
    out: list[tuple[str, date | None]] = []
    for m in _VN_DATE.finditer(text):
        d, mth, y = (int(x) for x in m.groups())
        try:
            out.append((m.group(0), date(y, mth, d)))
        except ValueError:  # 31/02/2025, 05/13/2025 (month 13 = a US-style date)...
            out.append((m.group(0), None))
    return out


def normalization_similarity(query: str, normalized: str) -> float:
    return SequenceMatcher(None, fold(query), fold(normalized)).ratio()


# ------------------------------------------------------- minimal JSON Schema check
_TYPES = {
    "object": dict, "array": list, "string": str, "boolean": bool, "null": type(None),
    "number": (int, float), "integer": int,
}


def _type_ok(value: Any, name: str) -> bool:
    if name in {"integer", "number"} and isinstance(value, bool):
        return False
    return isinstance(value, _TYPES[name])


def check_schema(schema: dict[str, Any], value: Any, path: str = "$") -> list[str]:
    """Subset of JSON Schema used by our two schema files (no $ref/oneOf/format)."""
    errors: list[str] = []
    types = schema.get("type")
    if types is not None:
        names = types if isinstance(types, list) else [types]
        if not any(_type_ok(value, n) for n in names):
            return [f"{path}: expected {types}, got {type(value).__name__}"]
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: must equal {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} not in {schema['enum']}")
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            errors.append(f"{path}: shorter than {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: longer than {schema['maxLength']}")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append(f"{path}: does not match {schema['pattern']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: < {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: > {schema['maximum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: <= {schema['exclusiveMinimum']}")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            errors.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: more than {schema['maxItems']} items")
        if schema.get("uniqueItems"):
            seen = [json.dumps(v, sort_keys=True, ensure_ascii=False) for v in value]
            if len(seen) != len(set(seen)):
                errors.append(f"{path}: items must be unique")
        if "items" in schema:
            for i, item in enumerate(value):
                errors += check_schema(schema["items"], item, f"{path}[{i}]")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing {key!r}")
        if schema.get("additionalProperties") is False:
            for key in value.keys() - props.keys():
                errors.append(f"{path}: unexpected {key!r}")
        for key, sub in props.items():
            if key in value:
                errors += check_schema(sub, value[key], f"{path}.{key}")
    return errors


def load_schema(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------- acronym expansions
# The LLM writes an acronym it is sure about as "QSDĐ (quyền sử dụng đất)": the acronym as the
# user typed it (spelling fixed), then its meaning in parentheses, so BM25 matches both forms.
_EXPANSION = re.compile(r"(?P<acronym>[^\s()]+)\s*\((?P<meaning>[^()]+)\)")
# Connector words often skipped by Vietnamese acronyms: BTNMT = Bộ Tài nguyên và Môi trường.
_CONNECTOR_WORDS = {"va", "cua", "cac", "voi", "hoac", "ve"}


def added_acronym_expansions(normalized: str, query: str) -> list[tuple[str, str]]:
    """(acronym, meaning) pairs the LLM added; meanings the user wrote themselves are not counted."""
    return [(m["acronym"], m["meaning"].strip()) for m in _EXPANSION.finditer(normalized)
            if not _contains(query, m["meaning"])]


def strip_added_expansions(normalized: str, query: str) -> str:
    """'chuyển nhượng QSDĐ (quyền sử dụng đất)' -> 'chuyển nhượng QSDĐ'.

    Removes every parenthesized meaning the user did not write in parentheses themselves, so the
    similarity check compares the user's own words only.
    """
    return _EXPANSION.sub(
        lambda m: m.group(0) if _contains(query, f"({m['meaning']})") else m["acronym"], normalized)


def acronym_letters_match(acronym: str, meaning: str) -> bool:
    """QSDĐ ~ 'quyền sử dụng đất' (q-s-d-đ). Blocks a meaning the letters cannot spell."""
    letters = re.sub(r"[^a-z]", "", fold(acronym))
    words = re.findall(r"\w+", fold(meaning))
    initials = "".join(w[0] for w in words)
    core = "".join(w[0] for w in words if w not in _CONNECTOR_WORDS)
    return bool(letters) and letters in {initials, core}


# ------------------------------------------------------------- derived fields
# Clarification types that stop retrieval; "ambiguity" still searches and shows the question.
BLOCKING_CLARIFICATIONS = {"intent", "temporal", "acronym"}
# Article/Clause/Point as users write them, with or without diacritics: "khoản 1 Điều 3",
# "dieu 45", "Đ45", "điểm a". (?<!\w) keeps "NĐ-CP" and "địa điểm" from matching.
_UNIT_PATTERNS = {
    "article": re.compile(r"(?<!\w)(?:điều|dieu|đ)\s*\.?\s*(\d+)", re.IGNORECASE),
    "clause": re.compile(r"(?<!\w)(?:khoản|khoan)\s*\.?\s*(\d+)", re.IGNORECASE),
    "point": re.compile(r"(?<!\w)(?:điểm|diem)\s+([a-zđ])(?!\w)", re.IGNORECASE),
}
_REF_CONNECTORS = re.compile(r"^(?:(?:của|cua|theo|tại|tai|trong|thuộc|thuoc)\s+)+|[\s,.;:]+$", re.IGNORECASE)


def parse_reference(surface: str) -> dict[str, Any]:
    """'khoản 1 Điều 3 Nghị định 101/2024/NĐ-CP' -> document '...101/2024/NĐ-CP', article 3, clause 1.

    Deterministic, so a number can only come from what the user wrote.
    """
    text = unicodedata.normalize("NFC", surface)
    found: dict[str, Any] = {}
    for unit, pattern in _UNIT_PATTERNS.items():
        match = pattern.search(text)
        value = match.group(1) if match else None
        found[unit] = (int(value) if unit != "point" else value.lower()) if value else None
        text = pattern.sub(" ", text)
    document = _REF_CONNECTORS.sub("", re.sub(r"\s+", " ", text).strip(" ,.;:")).strip()
    return {"document": document or None, **found}


def derive_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """Schema-valid LLM output -> full QueryUnderstanding used by the rest of the pipeline."""
    qu = deepcopy(payload)
    ctype = qu["clarification"]["type"]
    qu["action"] = "clarify" if ctype in BLOCKING_CLARIFICATIONS else "search"
    qu["ambiguous"] = ctype == "ambiguity"
    # Nothing to rephrase (e.g. an unclear query): dense search uses the corrected query itself.
    qu["rewrites"] = qu["rewrites"] or [qu["query_normalized"]]
    qu["references"] = [{**ref, **parse_reference(ref["surface"])} for ref in qu["references"]]
    return qu


# ------------------------------------------------------------- validation
def validate_query_understanding(
    payload: Any,
    *,
    query_raw: str,
    temporal_enabled: bool,
    reference_date: str | None = None,
) -> dict[str, Any]:
    """Structure (JSON Schema) + cross-field rules. Raises SchemaError listing every problem.

    Returns the QueryUnderstanding with the derived fields added (see derive_fields).
    This proves the JSON is consistent with the query, not that the model understood it.
    """
    errors = check_schema(load_schema(QU_SCHEMA_PATH), payload)
    if errors:
        raise SchemaError(errors)  # cross-field checks assume a well-formed object
    p = derive_fields(payload)
    raw, norm = query_raw, p["query_normalized"]
    clar, temp = p["clarification"], p["temporal"]
    raw_numbers = set(_numbers(raw))
    expansions = added_acronym_expansions(norm, raw)
    core = strip_added_expansions(norm, raw)  # the user's words, without meanings the LLM added

    def err(msg: str) -> None:
        errors.append(msg)

    # 1. query_normalized only fixes spelling (+ acronym meanings in parentheses): same numbers,
    #    close to the original wording once the added meanings are removed.
    if _numbers(core) != _numbers(raw):
        err("query_normalized must keep exactly the numbers of the query")
    similarity = normalization_similarity(raw, core)
    if similarity < MIN_NORMALIZATION_SIMILARITY:
        err(f"query_normalized drifts from the query (similarity {similarity:.2f}); fix spelling only")
    folded_raw = fold(raw)
    for acronym, meaning in expansions:
        label = f"{acronym} ({meaning})"
        if not re.search(rf"(?<!\w){re.escape(fold(acronym))}(?!\w)", folded_raw):
            err(f"{label}: {acronym!r} is not in the query")
        elif not acronym_letters_match(acronym, meaning):
            err(f"{label}: the meaning does not match the letters of {acronym!r}; ask instead of guessing")
        if re.search(r"\d", meaning):
            err(f"{label}: an acronym meaning must not contain numbers")

    # 2. Rewrites/terms add nothing the user did not say (blocks invented 'Điều 99', dates, amounts).
    for i, text in enumerate(p["rewrites"]):
        extra = sorted(set(_numbers(text)) - raw_numbers)
        if extra:
            err(f"rewrites[{i}] contains numbers not in the query: {extra}")
    if len({fold(t) for t in p["rewrites"]}) != len(p["rewrites"]):
        err("rewrites must be distinct")
    if p["ambiguous"] and len(p["rewrites"]) < 2:
        err("clarification.type=ambiguity requires one rewrite per reading (2-3)")
    for kw in p["keywords"]:
        if not _contains(norm, kw):
            err(f"keyword {kw!r} must be copied from query_normalized")
    for term in p["legal_terms"]:
        if re.search(r"\d", term):
            err(f"legal_terms must not contain numbers: {term!r}")

    # 3. References: only what the user wrote. Units and document are parsed from surface, so
    #    a surface found in the query cannot carry an invented number.
    for i, ref in enumerate(p["references"]):
        if not _contains(raw, ref["surface"]):
            err(f"references[{i}].surface {ref['surface']!r} does not occur in the query")
        if not ref["consistent_with_question"] and p["premise_note"] is None:
            err(f"references[{i}] does not fit the question but premise_note is null")

    # 4. clarification (action/ambiguous are derived from its type).
    ctype, question, acronym = clar["type"], clar["question"], clar["unknown_acronym"]
    if ctype is None and (question is not None or acronym is not None):
        err("clarification.type=null requires question=null and unknown_acronym=null")
    if ctype is not None and not (question or "").strip():
        err("clarification.type is set but question is empty")
    if ctype == "acronym":
        if not acronym or not _contains_phrase(raw, acronym):
            err("acronym clarification requires unknown_acronym taken from the query")
        elif any(fold(a) == fold(acronym) for a, _ in expansions):
            err(f"{acronym!r} is both expanded and asked about; do one or the other")
    elif acronym is not None:
        err("unknown_acronym is only valid for an acronym clarification")
    if ctype == "temporal" and not temporal_enabled:
        err("a temporal question is only allowed when temporal filtering is on")

    # 5. Temporal.
    mode = temp["mode"]
    if mode is None:
        if any(temp[k] is not None for k in ("start", "end", "surface")):
            err("temporal.mode=null requires start/end/surface = null")
        if temporal_enabled and p["action"] == "search":
            err("temporal filtering is on: give the time (temporal.mode) or ask for it (clarification.type=temporal)")
    else:
        if not temporal_enabled:
            err("temporal must be all null when temporal filtering is off")
        try:
            start, end = _iso(temp["start"]), _iso(temp["end"])
        except ValueError:
            start = end = None
        if start is None or end is None or start > end:
            err("temporal start/end must be valid ordered ISO dates")
        elif mode == "current" and (str(start) != reference_date or str(end) != reference_date):
            err("temporal.mode=current requires start = end = reference_date")
        if not (temp["surface"] and _contains(raw, temp["surface"])):
            err("temporal.surface must be the time phrase copied from the query")
        # Vietnamese date format: every DD/MM/YYYY written in the time phrase must be start or end.
        for written, day in vn_dates(temp["surface"] or ""):
            if day is None:
                err(f"temporal: {written!r} is not a valid DD/MM/YYYY date (Vietnamese order: day/month/year)")
            elif start is not None and day not in (start, end):
                err(f"temporal: {written!r} is DD/MM/YYYY (Vietnamese) = {day.isoformat()}; "
                    f"start/end must use it (got {temp['start']}..{temp['end']})")
        if ctype == "temporal":
            err("cannot ask for the time and give one at the same time")

    if errors:
        raise SchemaError(errors)
    return p


# ------------------------------------------------------------- doc registry
@dataclass
class DocumentRegistry:
    documents: list[dict[str, Any]]

    @classmethod
    def load(cls, path: Path = REGISTRY_PATH) -> "DocumentRegistry":
        return cls(json.loads(path.read_text(encoding="utf-8"))["documents"])

    def resolve(self, document: str | None) -> str | None:
        """doc_id for the document the user named, or None. Never guesses between documents."""
        if not document:
            return None
        compact = fold(document).replace(" ", "")
        hits = [d for d in self.documents if fold(d["doc_number"]).replace(" ", "") in compact]
        if len(hits) == 1:
            return hits[0]["doc_id"]
        want = fold(document)
        hits = [d for d in self.documents if want in {fold(a) for a in [*d["aliases"], d["short_name"]]}]
        return hits[0]["doc_id"] if len(hits) == 1 else None


_TIME_LABEL = re.compile(r"\s*\(thời điểm: [^)]*\)")


def strip_time_label(text: str) -> str:
    """Remove the notebook's '(thời điểm: X)' follow-up label from search text."""
    return _TIME_LABEL.sub("", text).strip()


def sparse_text(text: str) -> str:
    """BM25 text: no time label, no punctuation/symbols ('sao???!@122' -> 'sao 122').

    The BM25 tokenizer (\\w+) drops symbols anyway, so the tokens are unchanged; this only makes
    the stored/printed query equal to what BM25 actually matches. Numbers are kept on purpose:
    '122' may be a real reference (Điều 122) and the validator requires every number to be kept.
    """
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFC", strip_time_label(text))))


# Words that may sit inside a time phrase in one text and not the other ("trước 2025" in the
# query, "trước năm 2025" after the LLM fixed it).
_TIME_FILLERS = {"nam", "ngay", "thang"}


def _time_token(token: str) -> str:
    return str(int(token)) if token.isdigit() else fold(token)  # "01" == "1", "truoc" == "trước"


def drop_time_phrase(text: str, surface: str | None) -> str:
    """BM25 text without the time phrase: the time is already a hard filter (filters.temporal),
    and its numbers would only match unrelated numbers (document numbers, other dates).

    surface is checked against the raw query, so the match ignores accents, leading zeros and
    the fillers năm/ngày/tháng. No match: the text is returned unchanged.
    """
    tokens = sparse_text(text).split()
    want = [k for k in (_time_token(t) for t in re.findall(r"\w+", surface or "")) if k not in _TIME_FILLERS]
    if not want:
        return " ".join(tokens)
    keys = [_time_token(t) for t in tokens]
    for i in range(len(tokens)):
        j, n = i, 0
        while j < len(tokens) and n < len(want):
            if keys[j] == want[n]:
                n += 1
            elif keys[j] not in _TIME_FILLERS or j == i:
                break
            j += 1
        if n == len(want):
            while i > 0 and keys[i - 1] in _TIME_FILLERS:  # "vào năm 2025" with surface "2025"
                i -= 1
            return " ".join(tokens[:i] + tokens[j:])
    return " ".join(tokens)


# ------------------------------------------------------------- future dates
def clamp_temporal_to_today(
    temporal: dict[str, Any], today: str, surface: str | None = None
) -> tuple[dict[str, Any], str | None]:
    """Rule FUTURE-TIME: no date after TODAY is ever searched.

    TODAY = the day the user runs the system (temporal.reference_date; null in the config means
    the system date). The LLM copies the time the user asked for; Python then:

    - start > TODAY (the whole period is in the future, any mode) -> as_of TODAY..TODAY;
    - start <= TODAY < end (the period runs past today: "năm nay", "từ 2025 đến 2030") ->
      same mode, end = TODAY;
    - otherwise unchanged.

    Returns (temporal for the engine, notice shown to the user or None). The input is not modified.
    """
    start, end, t = date.fromisoformat(temporal["start"]), date.fromisoformat(temporal["end"]), date.fromisoformat(today)
    if end <= t:
        return dict(temporal), None
    asked = surface or (f"{start:%d/%m/%Y}" if start == end else f"{start:%d/%m/%Y} - {end:%d/%m/%Y}")
    if start > t:
        clamped = {"mode": "as_of", "start": today, "end": today}
        notice = (f'Thời điểm "{asked}" ở sau hôm nay ({t:%d/%m/%Y}): hệ thống không tra quy định tương lai, '
                  f"nên dùng ngày hôm nay {t:%d/%m/%Y} để truy vấn.")
    else:
        clamped = {"mode": temporal["mode"], "start": temporal["start"], "end": today}
        notice = (f'Khoảng thời gian "{asked}" kéo dài sau hôm nay ({t:%d/%m/%Y}): hệ thống chỉ tra từ '
                  f"{start:%d/%m/%Y} đến hôm nay {t:%d/%m/%Y}.")
    return clamped, notice


# ------------------------------------------------------------- adapter
def build_retrieval_request(
    qu: dict[str, Any],
    registry: DocumentRegistry,
    *,
    query_raw: str,
    temporal_enabled: bool = False,
    today: str | None = None,
    hard_filter_explicit_refs: bool = False,
    weights: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic mapping from a validated QueryUnderstanding to engine input.

    today: ISO date of TODAY (= reference_date). Required when temporal_enabled is true; any
    requested date after it is replaced by it (clamp_temporal_to_today).
    """
    w = weights or DEFAULT_WEIGHTS
    clar, norm = qu["clarification"], qu["query_normalized"]
    blocking = qu["action"] == "clarify"
    clarification = None if clar["type"] is None else dict(clar)

    # References: resolve against the corpus, never trust the LLM's document names.
    resolved: list[tuple[dict[str, Any], str]] = []
    unresolved: list[str] = []
    ignored: list[str] = []
    for ref in qu["references"]:
        doc_id = registry.resolve(ref["document"])
        if doc_id is None:
            if ref["document"]:
                unresolved.append(ref["surface"])
        elif ref["consistent_with_question"]:
            resolved.append((ref, doc_id))
        else:
            ignored.append(ref["surface"])

    # Sparse. Acronym meanings are already inline in query_normalized ("QSDĐ (quyền sử dụng đất)").
    sw = w["sparse"]
    # "(thời điểm: X)" is the notebook's label for a follow-up time answer: it tells the LLM which
    # time to use, but it is not search text (the time goes to filters.temporal), so drop it here.
    # The time phrase goes to filters.temporal only; it is dropped from every BM25 text.
    time_phrase = qu["temporal"]["surface"] if temporal_enabled and qu["temporal"]["mode"] else None
    bm25 = lambda text: drop_time_phrase(text, time_phrase)  # noqa: E731
    norm_text, raw_text = bm25(norm) or sparse_text(norm), bm25(query_raw) or sparse_text(query_raw)
    sparse = [{"text": norm_text, "weight": sw["normalized"], "role": "normalized"}]
    for role in ("keywords", "legal_terms"):
        terms = [t for t in (bm25(x) for x in qu[role]) if t]
        if terms:
            sparse.append({"text": " ".join(terms), "weight": sw[role], "role": role})
    for ref, _ in resolved:
        # Index text contains citation_surface ("Khoản 1 Điều 3 NGHỊ ĐỊNH ..."): lexical signal.
        if ref["article"] is not None:
            sparse.append({"text": sparse_text(ref["surface"]), "weight": sw["ref"], "role": "ref"})
    if norm_text != raw_text:  # identical tokens = the same BM25 search: skip the duplicate
        sparse.append({"text": raw_text, "weight": sw["raw_fallback"], "role": "raw_fallback"})
    combined = " ".join(dict.fromkeys([norm_text, *(t for t in (bm25(x) for x in qu["legal_terms"]) if t)]))

    # Dense: one vector per rewrite.
    dense = [{"text": t, "weight": w["dense"]["rewrite"], "role": "rewrite"} for t in qu["rewrites"]]

    # Filters (hard) and boosts (soft).
    doc_ids = list(dict.fromkeys(doc_id for _, doc_id in resolved))
    metadata = {"doc_id": doc_ids} if hard_filter_explicit_refs and doc_ids and qu["premise_note"] is None else {}
    temp = qu["temporal"]
    temporal, temporal_notice = None, None
    if temporal_enabled and temp["mode"]:
        if today is None:
            raise ValueError("build_retrieval_request: today (reference_date) is required when temporal_enabled")
        requested = {"mode": temp["mode"], "start": temp["start"], "end": temp["end"]}
        searched, temporal_notice = clamp_temporal_to_today(requested, today, temp["surface"])
        temporal = {**searched, "today": today, "clamped_to_today": temporal_notice is not None,
                    "requested": requested if temporal_notice else None}
    bw = w["boost"]
    units = [{"doc_id": doc_id, "article": ref["article"], "clause": ref["clause"], "point": ref["point"],
              "weight": bw["explicit_ref_unit"]} for ref, doc_id in resolved if ref["article"] is not None]

    request = {
        "schema_version": "retrieval-request-v4",
        "status": "clarify" if blocking else "search",
        "clarification": clarification,
        "sparse": {"queries": sparse, "combined_text": combined},
        "dense": {"queries": dense, "primary_text": qu["rewrites"][0]},
        "filters": {"metadata": metadata, "temporal": temporal},
        "boosts": {"doc_ids": [{"doc_id": d, "weight": bw["explicit_ref_doc"]} for d in doc_ids], "units": units},
        "diagnostics": {
            "action": "clarify" if blocking else ("correct" if norm != query_raw else "keep"),
            "unresolved_refs": unresolved, "ignored_refs": ignored,
            "temporal_notice": temporal_notice,
        },
    }
    # Conformance to retrieval_request.schema.json is checked in _self_test() and the notebook's
    # offline checks, not on every query: this function is deterministic code, not model output.
    return request


# ------------------------------------------------------------- self-test
def _self_test() -> None:
    registry = DocumentRegistry.load()
    lines = [json.loads(x) for x in EXAMPLES_PATH.read_text(encoding="utf-8").splitlines() if x.strip()]
    for case in lines:
        ctx, out = case["context"], case["output"]
        kw = dict(query_raw=ctx["query"], temporal_enabled=ctx["temporal_filtering_enabled"])
        qu = validate_query_understanding(out, reference_date=ctx["reference_date"], **kw)
        req = build_retrieval_request(qu, registry, today=ctx["reference_date"], **kw)
        assert req["status"] == case["expect_status"], (case["name"], req["status"])
        rr_errors = check_schema(load_schema(RR_SCHEMA_PATH), req)
        assert not rr_errors, (case["name"], rr_errors)
        print(f"OK  {case['name']:<22} status={req['status']:<7} action={req['diagnostics']['action']:<7} "
              f"sparse={len(req['sparse']['queries'])} dense={len(req['dense']['queries'])} "
              f"boosts={[b['doc_id'] for b in req['boosts']['doc_ids']]} "
              f"similarity={normalization_similarity(ctx['query'], strip_added_expansions(out['query_normalized'], ctx['query'])):.2f}")

    # Negative checks: the validator must reject these.
    base = next(c for c in lines if c["name"] == "explicit_ref_temporal")
    bad_cases = {
        "hallucinated ref": lambda o: o["references"][0].update(surface="Điều 99 Luật Đất đai"),
        "LLM-written article": lambda o: o["references"][0].update(article=99),  # parsed by Python now
        "invented keyword": lambda o: o.update(keywords=["thế chấp"]),
        "number in rewrite": lambda o: o.update(rewrites=["Nguyên tắc đo đạc theo Điều 45 Luật Đất đai"]),
        "temporal w/o surface": lambda o: o["temporal"].update(surface=None),
        "question rewritten": lambda o: o.update(query_normalized="Thủ tục cấp sổ đỏ lần đầu gồm những gì?"),
    }
    for label, mutate in bad_cases.items():
        out = json.loads(json.dumps(base["output"]))
        mutate(out)
        try:
            validate_query_understanding(out, query_raw=base["context"]["query"], temporal_enabled=True,
                                         reference_date=base["context"]["reference_date"])
        except SchemaError as exc:
            print(f"OK  rejects {label:<20} -> {exc.errors[0]}")
        else:
            raise AssertionError(f"validator accepted: {label}")

    # Acronym meanings: letters must spell the acronym; a meaning the user gave is accepted as-is.
    base = next(c for c in lines if c["name"] == "acronym_expanded")
    ctx = base["context"]
    acronym_cases = {
        "meaning not matching letters": ("điều kiện chuyển nhượng QSDĐ (quyền sở hữu nhà) hiện nay", False),
        "expanding a word not in query": ("điều kiện chuyển nhượng GCN (giấy chứng nhận) hiện nay", False),
        # Follow-up answer merged by the notebook: letters do not spell GCNQ, but the user said so.
        "meaning given by the user": ("thủ tục cấp GCNQ (giấy chứng nhận quyền sử dụng đất) hiện nay. "
                                      "GCNQ có nghĩa là giấy chứng nhận quyền sử dụng đất",
                                      "thủ tục cấp GCNQ hiện nay. GCNQ có nghĩa là giấy chứng nhận quyền sử dụng đất"),
    }
    for label, (normalized, accept) in acronym_cases.items():
        out = json.loads(json.dumps(base["output"]))
        query = accept or ctx["query"]
        accept = bool(accept)
        out.update(query_normalized=normalized, keywords=[])
        try:
            validate_query_understanding(out, query_raw=query, temporal_enabled=True, reference_date=ctx["reference_date"])
            ok = True
        except SchemaError as exc:
            ok, reason = False, exc.errors[0]
        assert ok == accept, (label, None if ok else reason)
        print(f"OK  {'accepts' if accept else 'rejects'} {label:<29}" + ("" if ok else f" -> {reason}"))
    for acronym, meaning in [("QSDĐ", "quyền sử dụng đất"), ("UBND", "ủy ban nhân dân"), ("GCN", "giấy chứng nhận"),
                             ("BTNMT", "Bộ Tài nguyên và Môi trường"), ("NOXH", "nhà ở xã hội"),
                             ("KDBĐS", "kinh doanh bất động sản"), ("NĐ-CP", "nghị định Chính phủ")]:
        assert acronym_letters_match(acronym, meaning), (acronym, meaning)
    print("OK  letters match for QSDĐ, UBND, GCN, BTNMT, NOXH, KDBĐS, NĐ-CP")

    # References: units and document come from the surface the user wrote.
    registry_cases = {
        "khoản 1 Điều 3 Nghị định 101/2024/NĐ-CP": ("101-2024-NĐ-CP", 3, 1, None),
        "điểm a khoản 2 Điều 45 Luật Đất đai": ("31-2024-QH15", 45, 2, "a"),
        "theo dieu 10 luat nha o": ("27-2023-QH15", 10, None, None),
        "Đ45 luật đđ": ("31-2024-QH15", 45, None, None),
        "Luật Nhà ở": ("27-2023-QH15", None, None, None),
        "nđ 101": ("101-2024-NĐ-CP", None, None, None),
        "Điều 5": (None, 5, None, None),
    }
    for surface, (doc_id, article, clause, point) in registry_cases.items():
        ref = parse_reference(surface)
        got = (registry.resolve(ref["document"]), ref["article"], ref["clause"], ref["point"])
        assert got == (doc_id, article, clause, point), (surface, ref, got)
    print(f"OK  parses {len(registry_cases)} reference surfaces (units + registry document)")

    # FUTURE-TIME rule: nothing after TODAY is searched.
    today = "2026-12-03"
    future_cases = {
        # requested (mode, start, end) -> searched (mode, start, end), clamped?
        ("as_of", "2024-09-01", "2024-09-01"): (("as_of", "2024-09-01", "2024-09-01"), False),  # past
        ("as_of", "2026-12-03", "2026-12-03"): (("as_of", "2026-12-03", "2026-12-03"), False),  # today
        ("as_of", "2028-05-01", "2028-05-01"): (("as_of", today, today), True),                  # future day
        ("as_of", "2028-01-01", "2028-12-31"): (("as_of", today, today), True),                  # future year
        ("as_of", "2026-01-01", "2026-12-31"): (("as_of", "2026-01-01", today), True),           # this year
        ("between", "2025-01-01", "2030-12-31"): (("between", "2025-01-01", today), True),       # runs past today
        ("before", "2028-01-01", "2028-01-01"): (("as_of", today, today), True),
        ("after", "2027-12-31", "2027-12-31"): (("as_of", today, today), True),
    }
    for (mode, start, end), (want, clamped) in future_cases.items():
        got, notice = clamp_temporal_to_today({"mode": mode, "start": start, "end": end}, today)
        assert (got["mode"], got["start"], got["end"]) == want and (notice is not None) == clamped, (mode, start, got)
    base = next(c for c in lines if c["name"] == "explicit_ref_temporal")
    # Same example, asked about 01/05/2028 instead of 01/09/2024.
    out = json.loads(json.dumps(base["output"], ensure_ascii=False).replace("01/09/2024", "01/05/2028")
                     .replace("2024-09-01", "2028-05-01"))
    query = base["context"]["query"].replace("01/09/2024", "01/05/2028")
    qu = validate_query_understanding(out, query_raw=query, temporal_enabled=True, reference_date=today)
    req = build_retrieval_request(qu, registry, query_raw=query, temporal_enabled=True, today=today)
    t = req["filters"]["temporal"]
    assert (t["mode"], t["start"], t["end"], t["clamped_to_today"]) == ("as_of", today, today, True)
    assert t["requested"]["start"] == "2028-05-01" and "03/12/2026" in req["diagnostics"]["temporal_notice"]
    assert req["status"] == "search" and not check_schema(load_schema(RR_SCHEMA_PATH), req)
    print(f"OK  future dates clamped to today ({len(future_cases)} cases + request)")

    # Vietnamese DD/MM/YYYY: "05/06/2025" is 5 June; reading it as 6 May (US order) is rejected.
    base = next(c for c in lines if c["name"] == "explicit_ref_temporal")
    query = base["context"]["query"].replace("01/09/2024", "05/06/2025")
    dmy_cases = {"2025-06-05": True, "2025-05-06": False}
    for iso, accept in dmy_cases.items():
        out = json.loads(json.dumps(base["output"], ensure_ascii=False).replace("01/09/2024", "05/06/2025")
                         .replace("2024-09-01", iso))
        try:
            validate_query_understanding(out, query_raw=query, temporal_enabled=True, reference_date=today)
            ok = True
        except SchemaError as exc:
            ok, reason = False, exc.errors[0]
        assert ok == accept, (iso, None if ok else reason)
    assert vn_dates("từ 01/01/2025 đến 3.12.2025") == [("01/01/2025", date(2025, 1, 1)), ("3.12.2025", date(2025, 12, 3))]
    assert vn_dates("ngày 31/02/2025")[0][1] is None and vn_dates("ngày 05/13/2025")[0][1] is None
    assert vn_dates("Nghị định 101/2024/NĐ-CP") == []
    print("OK  DD/MM/YYYY: 05/06/2025 = 2025-06-05 accepted, 2025-05-06 (US order) rejected")

    # The time phrase is a filter, not BM25 text (accents, "01" vs "1" and năm/ngày/tháng tolerated).
    time_cases = {
        ("Mua đất cần giấy tờ gì trước năm 2025?", "truoc 2025"): "Mua đất cần giấy tờ gì",
        ("nguyên tắc đo đạc tại ngày 01/09/2024 là gì", "tại ngày 1/9/2024"): "nguyên tắc đo đạc là gì",
        ("điều kiện chuyển nhượng hiện nay", "hiện nay"): "điều kiện chuyển nhượng",
        ("thủ tục tách thửa vào năm 2025", "2025"): "thủ tục tách thửa vào",
        ("Nghị định 101/2024/NĐ-CP năm 2025", "năm 2025"): "Nghị định 101 2024 NĐ CP",
        ("điều kiện tách thửa", "năm 2030"): "điều kiện tách thửa",  # no match: unchanged
    }
    for (text, surface), want in time_cases.items():
        assert drop_time_phrase(text, surface) == want, (text, surface, drop_time_phrase(text, surface))
    base = next(c for c in lines if c["name"] == "explicit_ref_temporal")
    qu = validate_query_understanding(base["output"], query_raw=base["context"]["query"],
                                      temporal_enabled=True, reference_date=today)
    req = build_retrieval_request(qu, registry, query_raw=base["context"]["query"], temporal_enabled=True, today=today)
    texts = [q["text"] for q in req["sparse"]["queries"]] + [req["sparse"]["combined_text"]]
    assert not any("09 2024" in t or "tại ngày" in t for t in texts), texts
    assert any("101 2024" in t for t in texts)  # the year inside the document number stays
    print(f"OK  time phrase dropped from BM25 ({len(time_cases)} cases + request)")


if __name__ == "__main__":
    _self_test()
