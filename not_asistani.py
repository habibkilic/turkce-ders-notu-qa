"""
Türkçe Ders Notu Soru-Cevap (Extractive QA + Mini-RAG) Çekirdek Modülü.

PDF veya düz metin (.txt) ders notlarını okur, örtüşmeli parçalara (chunk) böler,
çok dilli cümle gömme (embedding) modeli ile soruya en yakın parçaları bulur
ve Hugging Face ile fine-tune edilmiş Türkçe BERT Soru-Cevap modeliyle
metin içinden tam cevabı çıkarır.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Tuple

from pypdf import PdfReader

if TYPE_CHECKING:
    import numpy as np

try:
    import faiss  # type: ignore

    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def resolve_default_embedding_model() -> str:
    """Yerel `yerel_embedding_model` klasörü mevcutsa %100 offline olarak onu kullanır."""
    import sys

    candidates = []
    if getattr(sys, "frozen", False):
        candidates.append(
            os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "yerel_embedding_model")
        )
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(os.path.join(meipass, "yerel_embedding_model"))
    candidates.append(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "yerel_embedding_model")
    )
    for path in candidates:
        if os.path.isdir(path):
            return path
    return DEFAULT_EMBEDDING_MODEL


@dataclass
class TextChunk:
    """Ders notundan çıkarılan bir metin parçasını temsil eder."""

    chunk_id: int
    source_name: str
    page_number: int
    text: str


@dataclass
class QAResult:
    """Tek bir aday cevabı ve kaynak bilgisini temsil eder."""

    answer: str
    qa_score: float
    retrieval_score: float
    combined_score: float
    source_name: str
    page_number: int
    context: str
    start_char: int
    end_char: int


def clean_text(text: str) -> str:
    """PDF/metin içindeki gizli karakterleri, fazla boşlukları ve kırık satırları temizler."""
    text = (
        text.replace("\x00", " ")
        .replace("\xa0", " ")
        .replace("\u200b", "")
        .replace("\xad", "-")
    )
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\r\n|\r", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages_from_file(file_path: str) -> List[Tuple[int, str]]:
    """
    PDF veya TXT dosyasından (sayfa_numarası, metin) listesi döndürür.
    """
    ext = os.path.splitext(file_path)[1].lower()
    pages: List[Tuple[int, str]] = []

    if ext == ".pdf":
        reader = PdfReader(file_path)
        for idx, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            cleaned = clean_text(raw)
            if cleaned:
                pages.append((idx, cleaned))
    elif ext in {".txt", ".md"}:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            cleaned = clean_text(f.read())
        if cleaned:
            pages.append((1, cleaned))
    else:
        raise ValueError(f"Desteklenmeyen dosya türü: {ext}. Lütfen .pdf veya .txt yükleyin.")

    return pages


def chunk_pages(
    pages: List[Tuple[int, str]],
    source_name: str = "ders_notu",
    chunk_size_words: int = 220,
    overlap_words: int = 50,
) -> List[TextChunk]:
    """
    Sayfa metinlerini BERT'in maksimum token sınırına uygun örtüşmeli parçalara böler.
    """
    if overlap_words >= chunk_size_words:
        raise ValueError("overlap_words, chunk_size_words değerinden küçük olmalıdır.")

    chunks: List[TextChunk] = []
    chunk_id = 0
    step = chunk_size_words - overlap_words

    for page_num, page_text in pages:
        words = page_text.split()
        if not words:
            continue

        if len(words) <= chunk_size_words:
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    source_name=source_name,
                    page_number=page_num,
                    text=" ".join(words),
                )
            )
            chunk_id += 1
            continue

        for start in range(0, len(words), step):
            segment = words[start : start + chunk_size_words]
            if len(segment) < 15 and chunks:
                break
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    source_name=source_name,
                    page_number=page_num,
                    text=" ".join(segment),
                )
            )
            chunk_id += 1
            if start + chunk_size_words >= len(words):
                break

    return chunks


class DersNotuAsistani:
    """
    Eğitilmiş Türkçe Extractive QA modeli + Semantik Arama (FAISS/NumPy) motoru.
    """

    def __init__(
        self,
        qa_model_path: str,
        embedding_model_name: Optional[str] = None,
        device: Optional[int] = None,
    ) -> None:
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        if embedding_model_name is None:
            embedding_model_name = resolve_default_embedding_model()

        if device is None:
            self.device = 0 if torch.cuda.is_available() else -1
        else:
            self.device = device

        qa_local_only = os.path.isdir(qa_model_path)
        emb_local_only = os.path.isdir(embedding_model_name)

        self.torch_device = torch.device("cuda" if self.device >= 0 and torch.cuda.is_available() else "cpu")
        self.qa_model_path = qa_model_path
        self.embedding_model_name = embedding_model_name
        self.tokenizer = AutoTokenizer.from_pretrained(qa_model_path, local_files_only=qa_local_only)
        self.qa_model = AutoModelForQuestionAnswering.from_pretrained(
            qa_model_path, local_files_only=qa_local_only
        ).to(self.torch_device)
        self.qa_model.eval()

        emb_device = "cuda" if self.device >= 0 and torch.cuda.is_available() else "cpu"
        self.embedder = SentenceTransformer(
            embedding_model_name, device=emb_device, local_files_only=emb_local_only
        )

        self.chunks: List[TextChunk] = []
        self.embeddings: Optional[np.ndarray] = None
        self.faiss_index = None

    def _predict_qa(self, question: str, context: str, max_answer_len: int = 40) -> dict:
        """transformers v4 ve v5 uyumlu doğrudan extractive QA çıkarımı."""
        import numpy as np
        import torch

        inputs = self.tokenizer(
            question,
            context,
            truncation="only_second",
            max_length=384,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offset_mapping = inputs.pop("offset_mapping")[0].tolist()
        sequence_ids = inputs.sequence_ids(0)
        model_inputs = {k: v.to(self.torch_device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.qa_model(**model_inputs)

        start_probs = torch.softmax(outputs.start_logits[0], dim=-1).cpu().numpy()
        end_probs = torch.softmax(outputs.end_logits[0], dim=-1).cpu().numpy()

        best_score = -1.0
        best_span = (0, 0)
        top_s = np.argsort(start_probs)[-15:].tolist()
        top_e = np.argsort(end_probs)[-15:].tolist()

        for s in top_s:
            if sequence_ids[s] != 1 or offset_mapping[s] is None:
                continue
            for e in top_e:
                if e < s or (e - s + 1) > max_answer_len:
                    continue
                if sequence_ids[e] != 1 or offset_mapping[e] is None:
                    continue
                score = float(start_probs[s] * end_probs[e])
                if score > best_score:
                    best_score = score
                    best_span = (int(offset_mapping[s][0]), int(offset_mapping[e][1]))

        start_char, end_char = best_span
        answer = context[start_char:end_char].strip() if best_score > 0 and end_char > start_char else ""
        return {
            "answer": answer,
            "score": max(0.0, best_score),
            "start": start_char,
            "end": end_char,
        }

    def index_files(
        self,
        file_paths: List[str],
        raw_text: str = "",
        chunk_size_words: int = 220,
        overlap_words: int = 50,
    ) -> int:
        """
        Yüklenen PDF/TXT dosyalarını ve/veya yapıştırılan düz metni indeksler.
        Toplam oluşturulan parça (chunk) sayısını döndürür.
        """
        all_chunks: List[TextChunk] = []

        for path in file_paths:
            if not path or not os.path.exists(path):
                continue
            source_name = os.path.basename(path)
            pages = extract_pages_from_file(path)
            all_chunks.extend(
                chunk_pages(
                    pages=pages,
                    source_name=source_name,
                    chunk_size_words=chunk_size_words,
                    overlap_words=overlap_words,
                )
            )

        if raw_text and raw_text.strip():
            cleaned_raw = clean_text(raw_text)
            all_chunks.extend(
                chunk_pages(
                    pages=[(1, cleaned_raw)],
                    source_name="Yapıştırılan Not",
                    chunk_size_words=chunk_size_words,
                    overlap_words=overlap_words,
                )
            )

        if not all_chunks:
            raise ValueError("İndekslenecek geçerli bir metin bulunamadı.")

        for i, chunk in enumerate(all_chunks):
            chunk.chunk_id = i

        self.chunks = all_chunks
        texts = [c.text for c in self.chunks]

        emb = self.embedder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")
        self.embeddings = emb

        if FAISS_AVAILABLE:
            dim = emb.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(emb)
            self.faiss_index = index
        else:
            self.faiss_index = None

        return len(self.chunks)

    def retrieve(self, question: str, top_k: int = 4) -> List[Tuple[TextChunk, float]]:
        """Soruya anlamsal olarak en yakın top_k metin parçasını döndürür."""
        if not self.chunks or self.embeddings is None:
            raise RuntimeError("Önce en az bir ders notu yükleyip indekslemelisiniz.")

        k = min(top_k, len(self.chunks))
        q_emb = self.embedder.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")

        if self.faiss_index is not None:
            scores, indices = self.faiss_index.search(q_emb, k)
            return [
                (self.chunks[int(idx)], float(score))
                for idx, score in zip(indices[0], scores[0])
                if idx >= 0
            ]

        # FAISS kurulu değilse NumPy ile kosinüs benzerliği (normalize vektörlerde iç çarpım)
        import numpy as np

        sims = np.dot(self.embeddings, q_emb[0])
        top_indices = np.argsort(sims)[::-1][:k]
        return [(self.chunks[int(idx)], float(sims[int(idx)])) for idx in top_indices]

    def ask(
        self,
        question: str,
        top_k: int = 4,
        min_confidence: float = 0.08,
    ) -> Tuple[Optional[QAResult], List[QAResult]]:
        """
        Soruyu yanıtlar:
        1) En alakalı top_k parçayı bulur.
        2) Her parçayı eğitilmiş QA modeline vererek aday cevapları çıkarır.
        3) En yüksek skorlu cevabı ve tüm adayları döndürür.
        """
        question = question.strip()
        if not question:
            raise ValueError("Lütfen bir soru yazın.")

        retrieved = self.retrieve(question, top_k=top_k)
        candidates: List[QAResult] = []

        for chunk, retr_score in retrieved:
            pred = self._predict_qa(question=question, context=chunk.text, max_answer_len=40)
            answer_text = str(pred.get("answer", "")).strip()
            qa_score = float(pred.get("score", 0.0))
            start_char = int(pred.get("start", 0))
            end_char = int(pred.get("end", 0))

            if not answer_text:
                continue

            # QA model güvenini baskın tutarken retrieval skorunu da dengeleyici olarak ekle
            clamped_retr = max(0.0, min(1.0, retr_score))
            combined = 0.75 * qa_score + 0.25 * clamped_retr

            candidates.append(
                QAResult(
                    answer=answer_text,
                    qa_score=qa_score,
                    retrieval_score=retr_score,
                    combined_score=combined,
                    source_name=chunk.source_name,
                    page_number=chunk.page_number,
                    context=chunk.text,
                    start_char=start_char,
                    end_char=end_char,
                )
            )

        candidates.sort(key=lambda r: r.combined_score, reverse=True)

        if not candidates or candidates[0].qa_score < min_confidence:
            return None, candidates

        return candidates[0], candidates


def highlight_answer_markdown(result: QAResult) -> str:
    """Cevabı kaynak paragraf içinde kalın/vurgulu Markdown olarak işaretler."""
    ctx = result.context
    s, e = result.start_char, result.end_char
    if 0 <= s < e <= len(ctx):
        return f"{ctx[:s]}**`{ctx[s:e]}`**{ctx[e:]}"
    return ctx
