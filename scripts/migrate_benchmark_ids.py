"""Map benchmark relevant_unit_ids from an old Workstream A corpus to the current one.

IDs are matched by structural address (doc_id, unit_type, article, clause, point),
because the ID format changed (chapter/section scope, ISO version suffix).

Usage:
  python migrate_benchmark_ids.py OLD_ENRICHED_DIR NEW_ENRICHED_DIR IN.jsonl OUT.jsonl
IDs that are already valid in the new corpus are kept. IDs that cannot be mapped
to exactly one new unit are left unchanged and listed on stderr for manual review.
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path


def load(directory):
    units = []
    for f in sorted(glob.glob(str(Path(directory) / "*_enriched.json"))):
        units.extend(json.loads(Path(f).read_text(encoding="utf-8")))
    return units


def key(u):
    return (u["doc_id"], u["unit_type"], str(u.get("article")), str(u.get("clause")), str(u.get("point")))


def main(old_dir, new_dir, src, dst):
    old_by_id = {u["unit_id"]: u for u in load(old_dir)}
    new_units = load(new_dir)
    new_ids = {u["unit_id"] for u in new_units}
    new_by_key = defaultdict(list)
    for u in new_units:
        new_by_key[key(u)].append(u["unit_id"])

    mapped = kept = 0
    problems = []
    rows = []
    for line in Path(src).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out = []
        for uid in row.get("relevant_unit_ids", []):
            if uid in new_ids:
                out.append(uid)
                kept += 1
                continue
            old = old_by_id.get(uid)
            cands = new_by_key.get(key(old), []) if old else []
            if len(cands) == 1:
                out.append(cands[0])
                mapped += 1
            else:
                out.append(uid)
                problems.append((row.get("query_id"), uid, "not in old corpus" if not old else f"{len(cands)} candidates"))
        row["relevant_unit_ids"] = out
        rows.append(row)

    Path(dst).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"queries={len(rows)} mapped={mapped} already_valid={kept} unresolved={len(problems)} -> {dst}")
    for p in problems:
        print("UNRESOLVED", *p, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
