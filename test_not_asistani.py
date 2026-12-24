"""
not_asistani.py çekirdek fonksiyonları için otomatik birim testleri.
Çalıştırmak için: python -m unittest test_not_asistani.py -v
"""

import os
import unittest

from not_asistani import (
    QAResult,
    chunk_pages,
    clean_text,
    extract_pages_from_file,
    highlight_answer_markdown,
)


class TestNotAsistaniCore(unittest.TestCase):
    def setUp(self):
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.txt_path = os.path.join(self.base_dir, "ornek_ders_notu.txt")
        self.pdf_path = os.path.join(self.base_dir, "ornek_ders_notu.pdf")

    def test_clean_text_removes_hyphen_breaks_and_extra_spaces(self):
        raw = "yapay ze-\nka   ve   makine\r\n\r\n\r\nöğrenmesi"
        cleaned = clean_text(raw)
        self.assertIn("yapay zeka", cleaned)
        self.assertNotIn("   ", cleaned)
        self.assertNotIn("\n\n\n", cleaned)

    def test_extract_txt_file_preserves_turkish_chars(self):
        pages = extract_pages_from_file(self.txt_path)
        self.assertEqual(len(pages), 1)
        page_num, text = pages[0]
        self.assertEqual(page_num, 1)
        self.assertIn("Aşırı öğrenme", text)
        self.assertIn("BERTurk", text)

    def test_extract_pdf_file_multipage_and_turkish_chars(self):
        self.assertTrue(os.path.exists(self.pdf_path), "ornek_ders_notu.pdf bulunamadı")
        pages = extract_pages_from_file(self.pdf_path)
        self.assertEqual(len(pages), 3)
        full_text = "\n".join(text for _, text in pages)
        for expected in ["Yapay zeka", "Aşırı öğrenme", "Transformer", "BERTurk", "Exact Match"]:
            self.assertIn(expected, full_text)

    def test_chunk_pages_with_overlap(self):
        long_text = " ".join(f"kelime{i}" for i in range(500))
        chunks = chunk_pages([(1, long_text)], source_name="test.pdf", chunk_size_words=200, overlap_words=50)
        self.assertGreaterEqual(len(chunks), 3)
        # İlk parçanın son kelimeleri ikinci parçanın başında görünmeli (overlap doğrulaması)
        first_tail = chunks[0].text.split()[-10:]
        second_head = chunks[1].text.split()[:50]
        for word in first_tail:
            self.assertIn(word, second_head)

    def test_highlight_answer_markdown(self):
        res = QAResult(
            answer="2017",
            qa_score=0.95,
            retrieval_score=0.88,
            combined_score=0.93,
            source_name="ornek_ders_notu.pdf",
            page_number=3,
            context="Transformer mimarisi 2017 yılında tanıtılmıştır.",
            start_char=21,
            end_char=25,
        )
        highlighted = highlight_answer_markdown(res)
        self.assertEqual(highlighted, "Transformer mimarisi **`2017`** yılında tanıtılmıştır.")

    def test_parse_gradio_markdown_found_and_not_found(self):
        from desktop_app import parse_gradio_markdown

        ans_md = (
            "### Cevap\n**35 GB**\n\n"
            "- **Model Güven Skoru:** %61.9\n"
            "- **Kaynak:** `ornek_ders_notu.pdf` — **Sayfa 3**"
        )
        src_md = (
            "### Kaynak Paragraf (`ornek_ders_notu.pdf`, Sayfa 3)\n\n"
            "BERTurk modeli, **`35 GB`** boyutundaki Türkçe derlem üzerinde eğitilmiştir."
        )
        parsed = parse_gradio_markdown(ans_md, src_md)
        self.assertTrue(parsed.found)
        self.assertEqual(parsed.answer, "35 GB")
        self.assertAlmostEqual(parsed.confidence_pct, 61.9)
        self.assertEqual(parsed.source_label, "ornek_ders_notu.pdf — Sayfa 3")
        self.assertIsNotNone(parsed.highlight_span)
        s, e = parsed.highlight_span
        self.assertEqual(parsed.context_text[s:e], "35 GB")

        not_found = parse_gradio_markdown(
            "Ders notlarında bu soruya yeterince güvenilir bir cevap bulunamadı.", ""
        )
        self.assertFalse(not_found.found)

    def test_cover_page_filter_and_echo_answer_detection(self):
        from not_asistani import is_echo_answer, is_low_info_or_cover_page

        cover = (
            "Fakülte: Mühendislik ve Doğa Bilimleri Fakültesi Bölüm: Bilgisayar Mühendisliği "
            "Ders: Bilgisayar Mimarisi Dönem: 2025 - 2026 (Güz) Öğretim üyesi: Dr. Öğr. Üyesi "
            "İskenderun Teknik Üniversitesi 7. part"
        )
        self.assertTrue(is_low_info_or_cover_page(cover))
        self.assertTrue(is_low_info_or_cover_page("BELLEK"))

        real_slide = (
            "Adres yolu (address bus) belleğin hangi kutusuna ulaşacağımızı belirler. "
            "Belleğe bir verinin yazılması, adres yolundan verilen adrese veri yolundan "
            "gelen verinin yerleştirilmesi demektir. Adres yolu tek yönlüdür."
        )
        self.assertFalse(is_low_info_or_cover_page(real_slide))

        self.assertTrue(is_echo_answer("bilgisayar mimarisi nedir ne işe yarar", "Bilgisayar Mimarisi"))
        self.assertFalse(
            is_echo_answer(
                "Adres yolu ne işe yarar?",
                "belleğin hangi kutusuna ulaşacağımızı belirler",
            )
        )


if __name__ == "__main__":
    unittest.main()
