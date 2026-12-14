from pathlib import Path
import tempfile
import unittest

import pymupdf

from src.common import build_chunk_map, load_chunks
from src.db import DatabaseManager
from src.embed_chunks import sync_chunks_to_db
from src.ingest_all import build_merged_chunks


def _make_pdf(path: Path, pages: list[str]) -> None:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


class MultiBookIngestTests(unittest.TestCase):
    def test_build_merged_chunks_assigns_unique_ids_across_three_pdfs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_dir = tmp_dir / "raw"
            processed_dir = tmp_dir / "processed"
            raw_dir.mkdir()

            _make_pdf(raw_dir / "code_a.pdf", ["Code A page 1 rule 1.1", "Code A page 2 rule 1.2"])
            _make_pdf(raw_dir / "code_b.pdf", ["Code B page 1 rule 2.1"])
            _make_pdf(raw_dir / "code_c.pdf", ["Code C page 1 rule 3.1", "Code C page 2 rule 3.2"])

            pdfs = sorted(raw_dir.glob("*.pdf"))
            all_records, summaries = build_merged_chunks(pdfs, processed_dir=processed_dir)
            self.assertEqual(len(summaries), 3)

            merged = load_chunks(processed_dir / "all_codes.chunks.jsonl")
            chunk_map = build_chunk_map(merged)
            self.assertEqual(len(chunk_map), len(all_records))
            self.assertEqual(
                sorted({c["source"] for c in merged}),
                ["code_a.txt", "code_b.txt", "code_c.txt"],
            )

            db = DatabaseManager("sqlite:///:memory:")
            valid = [c for c in merged if str(c["text"]).strip()]
            docs = sync_chunks_to_db(merged, valid, "chroma", db)
            self.assertEqual(len(docs), 3)
            self.assertEqual(len(db.load_chunks()), len(valid))


if __name__ == "__main__":
    unittest.main()
