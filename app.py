"""
Yerel (Local) Web Arayüzü — Türkçe Ders Notu Soru-Cevap Asistanı

Kullanım:
1. Google Colab'da eğittiğiniz modeli indirip bu klasöre
   `egitilmis_turkce_qa_model` adıyla çıkarın
   (veya kendi Hugging Face Hub model adınızı MODEL_PATH olarak verin).
2. `python app.py` komutunu çalıştırın.
"""

from __future__ import annotations

import os
from typing import List, Optional

import gradio as gr

from not_asistani import DersNotuAsistani, highlight_answer_markdown

DEFAULT_MODEL_PATH = os.environ.get("QA_MODEL_PATH", "./egitilmis_turkce_qa_model")

_asistan_cache: dict[str, DersNotuAsistani] = {}


def get_asistan(model_path: str) -> DersNotuAsistani:
    model_path = model_path.strip()
    if not model_path:
        raise ValueError("Lütfen geçerli bir model klasör yolu veya Hugging Face model adı girin.")

    if model_path not in _asistan_cache:
        _asistan_cache[model_path] = DersNotuAsistani(qa_model_path=model_path)
    return _asistan_cache[model_path]


def _extract_paths(uploaded_files) -> List[str]:
    if not uploaded_files:
        return []
    if not isinstance(uploaded_files, list):
        uploaded_files = [uploaded_files]
    paths: List[str] = []
    for item in uploaded_files:
        if isinstance(item, str):
            paths.append(item)
        elif hasattr(item, "name"):
            paths.append(item.name)
    return paths


def index_notes(model_path: str, uploaded_files, raw_text: str) -> str:
    try:
        asistan = get_asistan(model_path)
        file_paths = _extract_paths(uploaded_files)
        chunk_count = asistan.index_files(file_paths=file_paths, raw_text=raw_text or "")
        return (
            f"Hazır! Ders notları başarıyla işlendi.\n"
            f"- Model: `{model_path}`\n"
            f"- Toplam parça (chunk) sayısı: **{chunk_count}**\n"
            f"- Artık sağ taraftan soru sorabilirsiniz."
        )
    except Exception as exc:
        return f"Hata oluştu: {exc}"


def answer_question(
    model_path: str,
    question: str,
    top_k: int,
    min_confidence: float,
) -> tuple[str, str]:
    try:
        asistan = get_asistan(model_path)
        best, candidates = asistan.ask(
            question=question,
            top_k=int(top_k),
            min_confidence=float(min_confidence),
        )

        if best is None:
            if candidates:
                top_cand = candidates[0]
                return (
                    f"Bu soruya ders notlarında yeterince güvenilir bir cevap bulunamadı "
                    f"(en yüksek güven skoru: %{top_cand.qa_score * 100:.1f}).",
                    f"**En yakın bulunan kaynak ({top_cand.source_name} - Sayfa {top_cand.page_number}):**\n\n"
                    f"{top_cand.context}",
                )
            return "Ders notlarında bu soruyla ilgili bir cevap bulunamadı.", ""

        answer_md = (
            f"### Cevap\n"
            f"**{best.answer}**\n\n"
            f"- **Model Güven Skoru:** %{best.qa_score * 100:.1f}\n"
            f"- **Anlamsal Eşleşme Skoru:** %{max(0.0, best.retrieval_score) * 100:.1f}\n"
            f"- **Kaynak:** `{best.source_name}` — **Sayfa {best.page_number}**"
        )

        source_lines = [
            f"### Cevabın Bulunduğu Paragraf (`{best.source_name}`, Sayfa {best.page_number})\n",
            highlight_answer_markdown(best),
        ]

        if len(candidates) > 1:
            source_lines.append("\n\n---\n### Diğer Aday Cevaplar")
            for idx, cand in enumerate(candidates[1:3], start=2):
                source_lines.append(
                    f"\n{idx}. **{cand.answer}** "
                    f"(Güven: %{cand.qa_score * 100:.1f} | {cand.source_name}, Sayfa {cand.page_number})"
                )

        return answer_md, "\n".join(source_lines)
    except Exception as exc:
        return f"Hata oluştu: {exc}", ""


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Türkçe Ders Notu Soru-Cevap Asistanı", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # Türkçe Ders Notu Soru-Cevap Asistanı
            Hugging Face ile fine-tune edilmiş **BERTurk Extractive QA** modeli kullanarak
            PDF ve metin ders notlarınızdan doğrudan cevap bulur.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 1. Model ve Ders Notu Yükleme")
                model_path_box = gr.Textbox(
                    label="Eğitilmiş Model Yolu veya Hugging Face Hub ID",
                    value=DEFAULT_MODEL_PATH,
                    placeholder="./egitilmis_turkce_qa_model veya kullanici/model-adi",
                )
                file_input = gr.File(
                    label="Ders Notu Yükle (.pdf veya .txt)",
                    file_count="multiple",
                    file_types=[".pdf", ".txt", ".md"],
                )
                raw_text_input = gr.Textbox(
                    label="Veya Ders Notunu Buraya Yapıştır",
                    lines=8,
                    placeholder="İsterseniz dosya yüklemek yerine ders notu metnini buraya yapıştırabilirsiniz...",
                )
                index_btn = gr.Button("Notları İşle ve İndeksle", variant="primary")
                status_md = gr.Markdown("Henüz ders notu yüklenmedi.")

            with gr.Column(scale=1):
                gr.Markdown("### 2. Ders Notuna Soru Sor")
                question_box = gr.Textbox(
                    label="Sorunuz",
                    placeholder="Örn: Aşırı öğrenmeyi önlemek için hangi yöntemler kullanılır?",
                )
                with gr.Accordion("Gelişmiş Ayarlar", open=False):
                    top_k_slider = gr.Slider(
                        minimum=1,
                        maximum=8,
                        value=4,
                        step=1,
                        label="Taranacak En Yakın Paragraf Sayısı (top_k)",
                    )
                    conf_slider = gr.Slider(
                        minimum=0.01,
                        maximum=0.80,
                        value=0.08,
                        step=0.01,
                        label="Minimum Güven Eşiği",
                    )
                ask_btn = gr.Button("Cevabı Bul", variant="primary")
                answer_output = gr.Markdown(label="Cevap")
                source_output = gr.Markdown(label="Kaynak Paragraf")

        index_btn.click(
            fn=index_notes,
            inputs=[model_path_box, file_input, raw_text_input],
            outputs=[status_md],
        )
        ask_btn.click(
            fn=answer_question,
            inputs=[model_path_box, question_box, top_k_slider, conf_slider],
            outputs=[answer_output, source_output],
        )
        question_box.submit(
            fn=answer_question,
            inputs=[model_path_box, question_box, top_k_slider, conf_slider],
            outputs=[answer_output, source_output],
        )

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch()
