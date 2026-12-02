import tempfile
import unittest
from pathlib import Path

import pymupdf

from src.pdf_parser import parse_pdf, save_text


class PdfParserTests(unittest.TestCase):
    def test_parse_pdf_rejects_missing_and_invalid_extension(self):
        with self.assertRaises(FileNotFoundError):
            parse_pdf(Path("non_existent_code.pdf"))

        with tempfile.TemporaryDirectory() as tmp:
            txt_path = Path(tmp) / "not_a_pdf.txt"
            txt_path.write_text("hello", encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_pdf(txt_path)

    def test_parse_pdf_and_save_text_with_page_markers(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "sample.pdf"
            doc = pymupdf.open()
            page1 = doc.new_page()
            page1.insert_text((72, 72), "3.1.1 Heating design temp >= 18C")
            doc.new_page()  # blank page
            doc.save(str(pdf_path))
            doc.close()

            page_texts, stats = parse_pdf(pdf_path)
            self.assertEqual(stats["total_pages"], 2)
            self.assertEqual(stats["success_pages"], 1)
            self.assertEqual(stats["blank_pages"], 1)
            self.assertIn("18C", page_texts[0])

            out_txt = Path(tmp) / "out.txt"
            save_text(page_texts, out_txt)
            saved = out_txt.read_text(encoding="utf-8")
            self.assertIn("========== PAGE 1 ==========", saved)
            self.assertIn("========== PAGE 2 ==========", saved)


if __name__ == "__main__":
    unittest.main()
