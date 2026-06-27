"""
scripts/merge_oversplit_doc.py (OPTIONAL — run before embedding if you have 10 spare minutes)

Audit finding: doc_id "cnrc_tarifs" alone produces 70 of 120 chunks (58% of
the entire dataset), with several chunks under 700 chars and mid-word cuts
(e.g. a chunk starting "pital est fixé..." instead of "capital est fixé...").
This happened because the upstream chunker split a long fee-table page on a
small fixed window without sentence-boundary awareness.

Effect if left as-is: cnrc_tarifs dominates nearest-neighbour search results
for almost any query, even ones that are not really about fees (drowns out
SARL/EURL/SPA legal-form chunks). This script merges consecutive cnrc_tarifs
chunks back up to ~1500 chars (matching the avg of the rest of the dataset)
on whitespace boundaries, preserving metadata + concatenated qa_pairs.

Usage:
    python scripts/merge_oversplit_doc.py
Output:
    data/chunks.jsonl is rewritten in place (a .bak backup is kept).
"""

import json
import shutil
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "chunks.jsonl"
TARGET_DOC_ID = "cnrc_tarifs"
# NOTE: cnrc_tarifs chunks individually average ~1700 chars (median 1803,
# p90 1829) -- NOT the ~624-char outliers seen in a couple of early samples.
# TARGET_CHAR_SIZE must be comfortably larger than a single chunk's size,
# or the merge loop flushes after every single input chunk and nothing
# actually merges (this was a real bug in the first version of this script
# -- confirmed by a live run showing "Before: 70 / After: 70", i.e. no-op).
# 5400 ~= 3 chunks per merged group -> 70 chunks become ~24.
TARGET_CHAR_SIZE = 5400


def merge_group(chunks_for_doc: list[dict]) -> list[dict]:
    chunks_for_doc = sorted(chunks_for_doc, key=lambda c: c["chunk_index"])
    merged = []
    buf_text, buf_qas, buf_meta = "", [], None
    idx = 0

    def flush():
        nonlocal buf_text, buf_qas, buf_meta, idx
        if not buf_text:
            return
        new_chunk = {
            "id": f"{TARGET_DOC_ID}_merged_{idx}",
            "doc_id": TARGET_DOC_ID,
            "chunk_index": idx,
            "text": buf_text.strip(),
            "char_count": len(buf_text.strip()),
            "token_est": int(len(buf_text.strip()) / 3.8),  # rough fr token estimate
            "qa_pairs": buf_qas,
            "metadata": buf_meta,
        }
        merged.append(new_chunk)
        idx += 1
        buf_text, buf_qas = "", []

    for c in chunks_for_doc:
        if len(buf_text) + len(c["text"]) > TARGET_CHAR_SIZE and buf_text:
            flush()
        buf_text += ("\n" if buf_text else "") + c["text"]
        buf_qas += c.get("qa_pairs", [])
        buf_meta = c["metadata"]  # last metadata wins; tier/authority identical across the doc

    flush()
    return merged


def main():
    backup = DATA_PATH.with_suffix(".jsonl.bak")
    shutil.copy(DATA_PATH, backup)
    print(f"Backup written to {backup}")

    chunks = [json.loads(l) for l in open(DATA_PATH, "r", encoding="utf-8")]
    target = [c for c in chunks if c["doc_id"] == TARGET_DOC_ID]
    others = [c for c in chunks if c["doc_id"] != TARGET_DOC_ID]

    print(f"Before: {len(target)} chunks for {TARGET_DOC_ID} (of {len(chunks)} total)")
    merged = merge_group(target)
    print(f"After:  {len(merged)} chunks for {TARGET_DOC_ID}")

    final = others + merged
    with open(DATA_PATH, "w", encoding="utf-8") as f:
        for c in final:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"Rewrote {DATA_PATH} with {len(final)} total chunks.")


if __name__ == "__main__":
    main()
