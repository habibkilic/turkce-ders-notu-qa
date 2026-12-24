"""
Türkçe Ders Notu Soru-Cevap Asistanı — Modern Windows Masaüstü Uygulaması

Özellikler:
- Çift Mod Desteği:
  1) Colab Canlı Sunucu (Online): Bilgisayarda PyTorch kurulu olmasa bile Colab'da
     çalışan Gradio sunucusundaki fine-tune edilmiş BERTurk modeline bağlanır.
  2) Yerel Model (Offline): Bilgisayarınızdaki ./egitilmis_turkce_qa_model klasörünü
     kullanarak tamamen internetsiz çalışır.
- Çoklu PDF / TXT yükleme, sayfa ve kelime istatistikleri
- Cevabın kaynak paragraf içinde vurgulu gösterimi
- Soru geçmişi, örnek sorular, cevabı panoya kopyalama, donmayan çok iş parçacıklı arayüz
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import sys
import threading
import tkinter as tk
import traceback
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from tkinter import filedialog, messagebox, ttk
from typing import List, Optional, Tuple

# PyInstaller --windowed modunda sys.stdout/stderr None olur; tqdm/transformers icin guvenli yonlendirme
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

from not_asistani import extract_pages_from_file


def _app_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def _resource_path(filename: str) -> str:
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = os.path.join(meipass, filename)
        if os.path.exists(bundled):
            return bundled
    return os.path.join(_app_dir(), filename)


APP_TITLE = "Türkçe Ders Notu Soru-Cevap Asistanı — BERTurk QA"
DEFAULT_GRADIO_URL = os.environ.get(
    "QA_GRADIO_URL", "https://6d09871f9bc05d23f8.gradio.live"
)
DEFAULT_LOCAL_MODEL = os.environ.get(
    "QA_MODEL_PATH",
    os.path.join(_app_dir(), "egitilmis_turkce_qa_model"),
)
SAMPLE_PDF_PATH = _resource_path("ornek_ders_notu.pdf")
APP_ICON_PATH = _resource_path("app_icon.ico")

# Modern Slate Dark renk paleti
COLORS = {
    "bg": "#0B1120",
    "card": "#111827",
    "card_border": "#1F2937",
    "input_bg": "#1E293B",
    "input_fg": "#F8FAFC",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
    "accent": "#3B82F6",
    "accent_hover": "#2563EB",
    "secondary": "#334155",
    "secondary_hover": "#475569",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "highlight_bg": "#FDE047",
    "highlight_fg": "#0F172A",
}


@dataclass
class UIAnswer:
    found: bool
    answer: str
    confidence_pct: float
    source_label: str
    context_text: str
    highlight_span: Optional[Tuple[int, int]] = None
    raw_message: str = ""
    extra_notes: str = ""


class GradioRemoteClient:
    """
    Sıfır dış bağımlılıkla (yalnızca Python standart kütüphanesi) Gradio 5/6
    sunucusunun /ui_index ve /ui_ask uç noktalarıyla konuşan hafif istemci.
    """

    def __init__(self, base_url: str, timeout: int = 90) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self.timeout = timeout

    def ping(self) -> bool:
        req = urllib.request.Request(f"{self.base_url}/gradio_api/info", method="GET")
        with urllib.request.urlopen(req, timeout=12) as resp:
            return resp.status == 200

    def _upload_file(self, file_path: str) -> dict:
        boundary = f"----GradioDesktopBoundary{uuid.uuid4().hex}"
        filename = os.path.basename(file_path)
        mime_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"

        with open(file_path, "rb") as f:
            file_bytes = f.read()

        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="files"; filename="{filename}"\r\n'
            f"Content-Type: {mime_type}\r\n\r\n"
        ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/gradio_api/upload",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            uploaded_paths = json.loads(resp.read().decode("utf-8"))

        if not uploaded_paths:
            raise RuntimeError("Dosya uzak sunucuya yüklenemedi.")

        return {
            "path": uploaded_paths[0],
            "orig_name": filename,
            "mime_type": mime_type,
            "meta": {"_type": "gradio.FileData"},
        }

    def _call_endpoint(self, endpoint: str, data: list) -> list:
        payload = json.dumps({"data": data}).encode("utf-8")
        post_req = urllib.request.Request(
            f"{self.base_url}/gradio_api/call/{endpoint}",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(post_req, timeout=self.timeout) as resp:
            post_json = json.loads(resp.read().decode("utf-8"))

        event_id = post_json.get("event_id")
        if not event_id:
            raise RuntimeError(f"Sunucu event_id döndürmedi: {post_json}")

        get_req = urllib.request.Request(
            f"{self.base_url}/gradio_api/call/{endpoint}/{event_id}",
            headers={"Accept": "text/event-stream"},
            method="GET",
        )
        last_event = ""
        with urllib.request.urlopen(get_req, timeout=self.timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if line.startswith("event:"):
                    last_event = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    data_str = line.split(":", 1)[1].strip()
                    if last_event == "error":
                        raise RuntimeError(f"Uzak sunucu hatası: {data_str}")
                    if last_event == "complete":
                        return json.loads(data_str)

        raise RuntimeError("Uzak sunucudan tamamlanma yanıtı alınamadı.")

    def index_notes(self, file_paths: List[str], raw_text: str = "") -> str:
        uploaded = []
        fallback_texts = []

        for path in file_paths:
            if not path or not os.path.exists(path):
                continue
            try:
                uploaded.append(self._upload_file(path))
            except Exception:
                # Upload başarısız olursa yerelde metni çıkarıp raw_text'e ekle
                pages = extract_pages_from_file(path)
                fallback_texts.append(
                    "\n\n".join(f"[{os.path.basename(path)} - Sayfa {p}] {t}" for p, t in pages)
                )

        merged_raw = "\n\n".join(x for x in [raw_text.strip(), *fallback_texts] if x)
        result = self._call_endpoint("ui_index", [uploaded if uploaded else None, merged_raw])
        return str(result[0]) if result else "İndeksleme tamamlandı."

    def ask(self, question: str, top_k: int = 4, min_conf: float = 0.04) -> UIAnswer:
        result = self._call_endpoint("ui_ask", [question, int(top_k), float(min_conf)])
        ans_md = str(result[0]) if len(result) > 0 else ""
        src_md = str(result[1]) if len(result) > 1 else ""
        return parse_gradio_markdown(ans_md, src_md)


def parse_gradio_markdown(ans_md: str, src_md: str) -> UIAnswer:
    """Gradio'nun döndürdüğü Markdown cevabını yapılandırılmış UIAnswer nesnesine çevirir."""
    if not ans_md.strip() or "yeterince güvenilir bir cevap bulunamadı" in ans_md.lower():
        return UIAnswer(
            found=False,
            answer="",
            confidence_pct=0.0,
            source_label="Kaynak eşleşmedi",
            context_text="",
            raw_message=ans_md.strip() or "Cevap bulunamadı.",
        )

    if ans_md.strip().lower().startswith("hata:"):
        raise RuntimeError(ans_md.strip())

    # Cevap satırı: ### Cevap\n**CEVAP**
    ans_match = re.search(r"###\s*Cevap\s*\n\*\*(.+?)\*\*", ans_md, flags=re.DOTALL)
    answer = ans_match.group(1).strip() if ans_match else ans_md.strip()

    # Güven skoru: %61.9
    conf_match = re.search(r"Model Güven Skoru:\*\*\s*%([0-9]+(?:\.[0-9]+)?)", ans_md)
    conf_pct = float(conf_match.group(1)) if conf_match else 0.0

    # Kaynak satırı: Kaynak: `dosya.pdf` — **Sayfa 3**
    src_match = re.search(r"Kaynak:\*\*\s*`([^`]+)`\s*[—-]\s*\*\*([^*]+)\*\*", ans_md)
    source_label = f"{src_match.group(1)} — {src_match.group(2)}" if src_match else "Ders Notu"

    # Kaynak paragraf ve vurgulanan span (**`...`**)
    clean_src = re.sub(r"^###[^\n]*\n+", "", src_md.strip())
    span = None
    hl_match = re.search(r"\*\*`(.+?)`\*\*", clean_src, flags=re.DOTALL)
    if hl_match:
        start = hl_match.start()
        highlighted = hl_match.group(1)
        clean_src = clean_src[:start] + highlighted + clean_src[hl_match.end() :]
        span = (start, start + len(highlighted))

    return UIAnswer(
        found=True,
        answer=answer,
        confidence_pct=conf_pct,
        source_label=source_label,
        context_text=clean_src,
        highlight_span=span,
        raw_message=ans_md,
    )


class DersNotuDesktopApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1260x820")
        self.root.minsize(1020, 680)
        self.root.configure(bg=COLORS["bg"])
        if os.path.exists(APP_ICON_PATH):
            try:
                self.root.iconbitmap(APP_ICON_PATH)
            except tk.TclError:
                pass

        self.selected_files: List[str] = []
        self.history: List[Tuple[str, UIAnswer]] = []
        self.local_asistan = None
        self.local_asistan_path = ""
        self.is_busy = False

        # Varsayılan mod: yerel model klasörü mevcutsa Yerel, yoksa Colab Online
        default_mode = "local" if os.path.isdir(DEFAULT_LOCAL_MODEL) else "remote"
        self.mode_var = tk.StringVar(value=default_mode)
        self.remote_url_var = tk.StringVar(value=DEFAULT_GRADIO_URL)
        self.local_path_var = tk.StringVar(value=DEFAULT_LOCAL_MODEL)
        self.top_k_var = tk.IntVar(value=6)
        self.min_conf_var = tk.DoubleVar(value=0.04)

        self._configure_styles()
        self._build_layout()
        self._update_mode_ui()

    def _configure_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "Dark.Horizontal.TProgressbar",
            troughcolor=COLORS["input_bg"],
            background=COLORS["accent"],
            bordercolor=COLORS["card_border"],
            lightcolor=COLORS["accent"],
            darkcolor=COLORS["accent"],
            thickness=8,
        )
        style.configure(
            "Conf.Horizontal.TProgressbar",
            troughcolor=COLORS["input_bg"],
            background=COLORS["success"],
            bordercolor=COLORS["card_border"],
            lightcolor=COLORS["success"],
            darkcolor=COLORS["success"],
            thickness=10,
        )

    def _make_button(
        self,
        parent,
        text: str,
        command,
        primary: bool = False,
        padx: int = 14,
        pady: int = 7,
    ) -> tk.Button:
        bg = COLORS["accent"] if primary else COLORS["secondary"]
        hover = COLORS["accent_hover"] if primary else COLORS["secondary_hover"]
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=COLORS["text"],
            activebackground=hover,
            activeforeground=COLORS["text"],
            relief=tk.FLAT,
            bd=0,
            cursor="hand2",
            font=("Segoe UI", 10, "bold" if primary else "normal"),
            padx=padx,
            pady=pady,
        )
        btn.bind("<Enter>", lambda _e: btn.configure(bg=hover))
        btn.bind("<Leave>", lambda _e: btn.configure(bg=bg))
        return btn

    def _build_layout(self) -> None:
        # 1) ÜST HEADER
        header = tk.Frame(self.root, bg=COLORS["card"], height=70)
        header.pack(fill=tk.X, side=tk.TOP)
        header.pack_propagate(False)

        left_hdr = tk.Frame(header, bg=COLORS["card"])
        left_hdr.pack(side=tk.LEFT, padx=20, pady=10)
        tk.Label(
            left_hdr,
            text="Türkçe Ders Notu Soru-Cevap Asistanı",
            bg=COLORS["card"],
            fg=COLORS["text"],
            font=("Segoe UI", 15, "bold"),
        ).pack(anchor="w")
        tk.Label(
            left_hdr,
            text="BERTurk (TQuAD 2.0 Fine-Tuned • EM %52.72 • F1 %72.62)  |  PDF Mini-RAG Masaüstü Uygulaması",
            bg=COLORS["card"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        ).pack(anchor="w")

        self.status_badge = tk.Label(
            header,
            text="● Hazır",
            bg="#172554",
            fg="#93C5FD",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
        )
        self.status_badge.pack(side=tk.RIGHT, padx=20)

        # 2) BAĞLANTI / MODEL ÇUBUĞU
        mode_bar = tk.Frame(
            self.root,
            bg=COLORS["card"],
            highlightthickness=1,
            highlightbackground=COLORS["card_border"],
        )
        mode_bar.pack(fill=tk.X, padx=16, pady=(12, 6))

        tk.Label(
            mode_bar,
            text="Çalışma Modu:",
            bg=COLORS["card"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT, padx=(12, 8), pady=8)

        for label, val in [
            ("Colab Canlı Sunucu (Online)", "remote"),
            ("Yerel Model Klasörü (Offline)", "local"),
        ]:
            rb = tk.Radiobutton(
                mode_bar,
                text=label,
                variable=self.mode_var,
                value=val,
                command=self._update_mode_ui,
                bg=COLORS["card"],
                fg=COLORS["text"],
                selectcolor=COLORS["input_bg"],
                activebackground=COLORS["card"],
                activeforeground=COLORS["text"],
                font=("Segoe UI", 9),
                cursor="hand2",
            )
            rb.pack(side=tk.LEFT, padx=(0, 12))

        self.target_entry = tk.Entry(
            mode_bar,
            bg=COLORS["input_bg"],
            fg=COLORS["input_fg"],
            insertbackground=COLORS["text"],
            relief=tk.FLAT,
            font=("Segoe UI", 9),
            width=48,
        )
        self.target_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8, pady=8, ipady=4)

        self.mode_action_btn = self._make_button(
            mode_bar, "Bağlantıyı Test Et", self._on_mode_action, primary=False, padx=12, pady=4
        )
        self.mode_action_btn.pack(side=tk.RIGHT, padx=(4, 12), pady=6)

        # 3) ANA İKİ SÜTUNLU ALAN
        main = tk.Frame(self.root, bg=COLORS["bg"])
        main.pack(fill=tk.BOTH, expand=True, padx=16, pady=(6, 14))
        main.columnconfigure(0, weight=4, uniform="col")
        main.columnconfigure(1, weight=6, uniform="col")
        main.rowconfigure(0, weight=1)

        self._build_left_panel(main)
        self._build_right_panel(main)

    def _build_left_panel(self, parent: tk.Frame) -> None:
        left = tk.Frame(
            parent,
            bg=COLORS["card"],
            highlightthickness=1,
            highlightbackground=COLORS["card_border"],
        )
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        tk.Label(
            left,
            text="1. Ders Notlarını Yükle (.pdf / .txt)",
            bg=COLORS["card"],
            fg=COLORS["text"],
            font=("Segoe UI", 12, "bold"),
        ).pack(anchor="w", padx=16, pady=(14, 8))

        btn_row = tk.Frame(left, bg=COLORS["card"])
        btn_row.pack(fill=tk.X, padx=16, pady=(0, 8))
        self._make_button(btn_row, "+ PDF / TXT Ekle", self._add_files, primary=False, padx=10, pady=5).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        self._make_button(btn_row, "Örnek PDF Yükle", self._load_sample_pdf, primary=False, padx=10, pady=5).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        self._make_button(btn_row, "Temizle", self._clear_files, primary=False, padx=10, pady=5).pack(
            side=tk.RIGHT
        )

        # Seçili dosyalar listesi
        list_frame = tk.Frame(left, bg=COLORS["input_bg"])
        list_frame.pack(fill=tk.X, padx=16, pady=(0, 10))
        self.file_listbox = tk.Listbox(
            list_frame,
            height=5,
            bg=COLORS["input_bg"],
            fg=COLORS["text"],
            selectbackground=COLORS["accent"],
            selectforeground=COLORS["text"],
            relief=tk.FLAT,
            bd=6,
            font=("Segoe UI", 9),
        )
        self.file_listbox.pack(fill=tk.X)

        tk.Label(
            left,
            text="Veya Düz Metin Ders Notunu Yapıştır:",
            bg=COLORS["card"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=16, pady=(2, 4))

        self.raw_text_box = tk.Text(
            left,
            height=8,
            bg=COLORS["input_bg"],
            fg=COLORS["input_fg"],
            insertbackground=COLORS["text"],
            relief=tk.FLAT,
            bd=8,
            wrap=tk.WORD,
            font=("Segoe UI", 9),
        )
        self.raw_text_box.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 10))

        self.index_btn = self._make_button(
            left, "Notları İşle ve İndeksle", self._start_indexing, primary=True, padx=14, pady=9
        )
        self.index_btn.pack(fill=tk.X, padx=16, pady=(0, 8))

        self.progress = ttk.Progressbar(
            left, mode="indeterminate", style="Dark.Horizontal.TProgressbar"
        )
        self.progress.pack(fill=tk.X, padx=16, pady=(0, 6))

        self.index_status_lbl = tk.Label(
            left,
            text="Başlamak için bir PDF/TXT ekleyin veya metin yapıştırıp 'Notları İşle' butonuna tıklayın.",
            bg=COLORS["card"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
            wraplength=420,
            justify=tk.LEFT,
        )
        self.index_status_lbl.pack(anchor="w", padx=16, pady=(0, 10))

        # Geçmiş sorular paneli
        tk.Label(
            left,
            text="Son Sorular (Tıklayarak Görüntüle)",
            bg=COLORS["card"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=16, pady=(2, 4))

        self.history_listbox = tk.Listbox(
            left,
            height=5,
            bg=COLORS["input_bg"],
            fg=COLORS["text"],
            selectbackground=COLORS["accent"],
            relief=tk.FLAT,
            bd=6,
            font=("Segoe UI", 9),
        )
        self.history_listbox.pack(fill=tk.X, padx=16, pady=(0, 14))
        self.history_listbox.bind("<<ListboxSelect>>", self._on_history_select)

    def _build_right_panel(self, parent: tk.Frame) -> None:
        right = tk.Frame(
            parent,
            bg=COLORS["card"],
            highlightthickness=1,
            highlightbackground=COLORS["card_border"],
        )
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 0))

        tk.Label(
            right,
            text="2. Ders Notuna Soru Sor",
            bg=COLORS["card"],
            fg=COLORS["text"],
            font=("Segoe UI", 12, "bold"),
        ).pack(anchor="w", padx=16, pady=(14, 8))

        # Soru giriş satırı
        q_row = tk.Frame(right, bg=COLORS["card"])
        q_row.pack(fill=tk.X, padx=16, pady=(0, 6))

        self.question_entry = tk.Entry(
            q_row,
            bg=COLORS["input_bg"],
            fg=COLORS["input_fg"],
            insertbackground=COLORS["text"],
            relief=tk.FLAT,
            font=("Segoe UI", 11),
        )
        self.question_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=8, padx=(0, 8))
        self.question_entry.bind("<Return>", lambda _e: self._start_asking())

        self.ask_btn = self._make_button(
            q_row, "Cevabı Bul", self._start_asking, primary=True, padx=18, pady=8
        )
        self.ask_btn.pack(side=tk.RIGHT)

        # Hızlı örnek soru çipleri
        chip_row = tk.Frame(right, bg=COLORS["card"])
        chip_row.pack(fill=tk.X, padx=16, pady=(0, 8))
        tk.Label(
            chip_row, text="Örnekler:", bg=COLORS["card"], fg=COLORS["muted"], font=("Segoe UI", 8)
        ).pack(side=tk.LEFT, padx=(0, 6))

        sample_questions = [
            ("BERTurk derlemi?", "BERTurk modeli ne kadar büyüklükte bir derlem üzerinde eğitilmiştir?"),
            ("Transformer yılı?", "Transformer mimarisi hangi yıl tanıtılmıştır?"),
            ("Aşırı öğrenme?", "Aşırı öğrenmeyi önlemek için hangi yöntemler kullanılır?"),
            ("Notta olmayan soru", "Osmanlı İmparatorluğu ne zaman kuruldu?"),
        ]
        for short_txt, full_q in sample_questions:
            chip = tk.Button(
                chip_row,
                text=short_txt,
                command=lambda q=full_q: self._fill_question(q),
                bg="#1E293B",
                fg="#CBD5E1",
                activebackground="#334155",
                activeforeground="#FFFFFF",
                relief=tk.FLAT,
                bd=0,
                cursor="hand2",
                font=("Segoe UI", 8),
                padx=8,
                pady=3,
            )
            chip.pack(side=tk.LEFT, padx=(0, 6))

        # Parametre satırı (top_k & min_confidence)
        param_row = tk.Frame(right, bg=COLORS["card"])
        param_row.pack(fill=tk.X, padx=16, pady=(0, 10))

        tk.Label(
            param_row, text="Paragraf Sayısı (top_k):", bg=COLORS["card"], fg=COLORS["muted"], font=("Segoe UI", 9)
        ).pack(side=tk.LEFT)
        tk.Scale(
            param_row,
            from_=1,
            to=12,
            orient=tk.HORIZONTAL,
            variable=self.top_k_var,
            bg=COLORS["card"],
            fg=COLORS["text"],
            troughcolor=COLORS["input_bg"],
            highlightthickness=0,
            length=110,
            font=("Segoe UI", 8),
        ).pack(side=tk.LEFT, padx=(6, 18))

        tk.Label(
            param_row, text="Min. Güven Eşiği:", bg=COLORS["card"], fg=COLORS["muted"], font=("Segoe UI", 9)
        ).pack(side=tk.LEFT)
        tk.Scale(
            param_row,
            from_=0.01,
            to=0.50,
            resolution=0.01,
            orient=tk.HORIZONTAL,
            variable=self.min_conf_var,
            bg=COLORS["card"],
            fg=COLORS["text"],
            troughcolor=COLORS["input_bg"],
            highlightthickness=0,
            length=130,
            font=("Segoe UI", 8),
        ).pack(side=tk.LEFT, padx=(6, 0))

        # CEVAP KARTI
        ans_card = tk.Frame(
            right,
            bg="#0F172A",
            highlightthickness=1,
            highlightbackground="#334155",
        )
        ans_card.pack(fill=tk.X, padx=16, pady=(2, 12))

        ans_top = tk.Frame(ans_card, bg="#0F172A")
        ans_top.pack(fill=tk.X, padx=14, pady=(10, 4))
        tk.Label(
            ans_top,
            text="BULUNAN CEVAP",
            bg="#0F172A",
            fg="#60A5FA",
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT)
        self._make_button(ans_top, "Kopyala", self._copy_answer, primary=False, padx=10, pady=3).pack(
            side=tk.RIGHT
        )

        self.answer_lbl = tk.Label(
            ans_card,
            text="Henüz soru sorulmadı.",
            bg="#0F172A",
            fg=COLORS["text"],
            font=("Segoe UI", 13, "bold"),
            wraplength=640,
            justify=tk.LEFT,
            anchor="w",
        )
        self.answer_lbl.pack(fill=tk.X, padx=14, pady=(4, 10))

        meta_row = tk.Frame(ans_card, bg="#0F172A")
        meta_row.pack(fill=tk.X, padx=14, pady=(0, 12))

        self.conf_lbl = tk.Label(
            meta_row,
            text="Model Güven Skoru: —",
            bg="#0F172A",
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        )
        self.conf_lbl.pack(side=tk.LEFT, padx=(0, 10))

        self.conf_bar = ttk.Progressbar(
            meta_row, maximum=100, value=0, length=140, style="Conf.Horizontal.TProgressbar"
        )
        self.conf_bar.pack(side=tk.LEFT, padx=(0, 18))

        self.source_badge = tk.Label(
            meta_row,
            text="Kaynak: —",
            bg="#1E293B",
            fg="#E2E8F0",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=3,
        )
        self.source_badge.pack(side=tk.RIGHT)

        # KAYNAK PARAGRAF ALANI
        tk.Label(
            right,
            text="Kaynak Paragraf (Cevap Sarı ile Vurgulanır)",
            bg=COLORS["card"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=16, pady=(0, 4))

        src_frame = tk.Frame(right, bg=COLORS["input_bg"])
        src_frame.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 14))

        scrollbar = tk.Scrollbar(src_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.source_text = tk.Text(
            src_frame,
            bg=COLORS["input_bg"],
            fg="#E2E8F0",
            relief=tk.FLAT,
            bd=10,
            wrap=tk.WORD,
            font=("Segoe UI", 10),
            yscrollcommand=scrollbar.set,
            state=tk.DISABLED,
        )
        self.source_text.pack(fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.source_text.yview)
        self.source_text.tag_configure(
            "highlight",
            background=COLORS["highlight_bg"],
            foreground=COLORS["highlight_fg"],
            font=("Segoe UI", 10, "bold"),
        )

    def _update_mode_ui(self) -> None:
        if self.mode_var.get() == "remote":
            self.target_entry.configure(textvariable=self.remote_url_var)
            self.mode_action_btn.configure(text="Bağlantıyı Test Et")
            self._set_badge("● Mod: Colab Online", "#172554", "#93C5FD")
        else:
            self.target_entry.configure(textvariable=self.local_path_var)
            self.mode_action_btn.configure(text="Model Klasörü Seç...")
            self._set_badge("● Mod: Yerel Offline", "#064E3B", "#6EE7B7")

    def _set_badge(self, text: str, bg: str, fg: str) -> None:
        self.status_badge.configure(text=text, bg=bg, fg=fg)

    def _set_busy(self, busy: bool, message: Optional[str] = None) -> None:
        self.is_busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        self.index_btn.configure(state=state)
        self.ask_btn.configure(state=state)
        if busy:
            self.progress.start(12)
            if message:
                self.index_status_lbl.configure(text=message, fg="#93C5FD")
        else:
            self.progress.stop()

    def _on_mode_action(self) -> None:
        if self.mode_var.get() == "local":
            chosen = filedialog.askdirectory(title="Eğitilmiş BERTurk Model Klasörünü Seçin")
            if chosen:
                self.local_path_var.set(chosen)
            return

        url = self.remote_url_var.get().strip()
        if not url:
            messagebox.showwarning("Uyarı", "Lütfen geçerli bir Colab Gradio URL'si girin.")
            return

        self._set_busy(True, "Colab Gradio sunucusu kontrol ediliyor...")

        def worker():
            try:
                ok = GradioRemoteClient(url).ping()
                if ok:
                    self.root.after(
                        0,
                        lambda: (
                            self._set_busy(False),
                            self._set_badge("● Colab Sunucusu Aktif", "#064E3B", "#6EE7B7"),
                            self.index_status_lbl.configure(
                                text=f"Bağlantı başarılı: {url}", fg=COLORS["success"]
                            ),
                        ),
                    )
            except Exception as exc:
                self.root.after(
                    0,
                    lambda err=exc: (
                        self._set_busy(False),
                        self._set_badge("● Sunucu Erişilemez", "#7F1D1D", "#FCA5A5"),
                        self.index_status_lbl.configure(
                            text=f"Sunucuya bağlanılamadı: {err}", fg=COLORS["danger"]
                        ),
                    ),
                )

        threading.Thread(target=worker, daemon=True).start()

    def _add_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Ders Notu Seçin (.pdf veya .txt)",
            filetypes=[("Ders Notları", "*.pdf *.txt *.md"), ("Tüm Dosyalar", "*.*")],
        )
        for p in paths:
            if p not in self.selected_files:
                self.selected_files.append(p)
        self._refresh_file_list()

    def _load_sample_pdf(self) -> None:
        if not os.path.exists(SAMPLE_PDF_PATH):
            messagebox.showerror("Bulunamadı", f"Örnek PDF bulunamadı:\n{SAMPLE_PDF_PATH}")
            return
        if SAMPLE_PDF_PATH not in self.selected_files:
            self.selected_files.append(SAMPLE_PDF_PATH)
        self._refresh_file_list()

    def _clear_files(self) -> None:
        self.selected_files.clear()
        self._refresh_file_list()
        self.raw_text_box.delete("1.0", tk.END)

    def _refresh_file_list(self) -> None:
        self.file_listbox.delete(0, tk.END)
        for path in self.selected_files:
            name = os.path.basename(path)
            try:
                pages = extract_pages_from_file(path)
                word_cnt = sum(len(t.split()) for _, t in pages)
                self.file_listbox.insert(tk.END, f"  {name}   ({len(pages)} sayfa, ~{word_cnt} kelime)")
            except Exception:
                self.file_listbox.insert(tk.END, f"  {name}")

    def _fill_question(self, q: str) -> None:
        self.question_entry.delete(0, tk.END)
        self.question_entry.insert(0, q)
        self.question_entry.focus_set()

    def _ensure_local_asistan(self):
        model_path = self.local_path_var.get().strip()
        if not model_path or not os.path.isdir(model_path):
            raise FileNotFoundError(
                f"Yerel model klasörü bulunamadı: '{model_path}'.\n"
                "Colab'dan 'egitilmis_turkce_qa_model.zip' indirip bu klasöre çıkarın "
                "veya üstten 'Colab Canlı Sunucu (Online)' modunu seçin."
            )
        if self.local_asistan is None or self.local_asistan_path != model_path:
            from not_asistani import DersNotuAsistani

            self.local_asistan = DersNotuAsistani(qa_model_path=model_path)
            self.local_asistan_path = model_path
        return self.local_asistan

    def _start_indexing(self) -> None:
        if self.is_busy:
            return
        raw_text = self.raw_text_box.get("1.0", tk.END).strip()
        if not self.selected_files and not raw_text:
            messagebox.showwarning("Ders Notu Yok", "Lütfen en az bir PDF/TXT ekleyin veya metin yapıştırın.")
            return

        mode = self.mode_var.get()
        files_copy = list(self.selected_files)
        remote_url = self.remote_url_var.get().strip()

        self._set_busy(True, "Ders notları okunuyor ve vektör indeksi oluşturuluyor...")

        def worker():
            try:
                if mode == "remote":
                    client = GradioRemoteClient(remote_url)
                    msg = client.index_notes(files_copy, raw_text)
                    clean_msg = msg.replace("**", "")
                else:
                    asistan = self._ensure_local_asistan()
                    count = asistan.index_files(files_copy, raw_text=raw_text)
                    st = getattr(asistan, "last_index_stats", {}) or {}
                    details = [f"Yerel indeks hazır! Toplam {count} metin parçası işlendi."]
                    if st.get("total_pdf_pages", 0) > 0:
                        details.append(
                            f"({st['total_pdf_pages']} PDF sayfası: {st['text_pages']} metinli, "
                            f"{st['image_or_empty_pages']} görsel/boş, {st['skipped_cover_pages']} kapak filtrelendi)"
                        )
                    clean_msg = " ".join(details)

                self.root.after(
                    0,
                    lambda m=clean_msg: (
                        self._set_busy(False),
                        self._set_badge("● Notlar İndekslendi", "#064E3B", "#6EE7B7"),
                        self.index_status_lbl.configure(text=m, fg=COLORS["success"]),
                    ),
                )
            except Exception as exc:
                self.root.after(
                    0,
                    lambda err=exc: (
                        self._set_busy(False),
                        self._set_badge("● İşlem Hatası", "#7F1D1D", "#FCA5A5"),
                        self.index_status_lbl.configure(text=f"Hata: {err}", fg=COLORS["danger"]),
                        messagebox.showerror("İndeksleme Hatası", str(err)),
                    ),
                )

        threading.Thread(target=worker, daemon=True).start()

    def _start_asking(self) -> None:
        if self.is_busy:
            return
        question = self.question_entry.get().strip()
        if not question:
            messagebox.showwarning("Soru Boş", "Lütfen bir soru yazın.")
            return

        mode = self.mode_var.get()
        remote_url = self.remote_url_var.get().strip()
        top_k = int(self.top_k_var.get())
        min_conf = float(self.min_conf_var.get())

        self._set_busy(True, "BERTurk modeli cevabı arıyor...")

        def worker():
            try:
                if mode == "remote":
                    client = GradioRemoteClient(remote_url)
                    ui_ans = client.ask(question, top_k=top_k, min_conf=min_conf)
                else:
                    asistan = self._ensure_local_asistan()
                    best, cands = asistan.ask(question, top_k=top_k, min_confidence=min_conf)
                    if best is None:
                        extra_lines = []
                        if cands:
                            extra_lines.append("En yakın bulunan ilgili sayfalar:")
                            for idx, c in enumerate(cands[:3], start=1):
                                extra_lines.append(
                                    f"  {idx}) {c.source_name} — Sayfa {c.page_number} "
                                    f"(Benzerlik: %{max(0.0, c.retrieval_score)*100:.0f})"
                                )
                        ui_ans = UIAnswer(
                            found=False,
                            answer="",
                            confidence_pct=0.0,
                            source_label=(
                                f"{cands[0].source_name} — Sayfa {cands[0].page_number}"
                                if cands
                                else "Kaynak eşleşmedi"
                            ),
                            context_text=cands[0].context if cands else "",
                            raw_message=(
                                "Bu sorunun doğrudan cevabı yüklenen notlarda bulunamadı "
                                "(en yakın ilgili sayfa aşağıda gösteriliyor)."
                            ),
                            extra_notes="\n".join(extra_lines),
                        )
                    else:
                        alt_lines = []
                        for idx, c in enumerate(cands[1:3], start=2):
                            alt_lines.append(
                                f"{idx}. {c.answer}  (Güven: %{c.qa_score*100:.1f} | "
                                f"{c.source_name} — Sayfa {c.page_number})"
                            )
                        ui_ans = UIAnswer(
                            found=True,
                            answer=best.answer,
                            confidence_pct=best.qa_score * 100.0,
                            source_label=f"{best.source_name} — Sayfa {best.page_number}",
                            context_text=best.context,
                            highlight_span=(best.start_char, best.end_char),
                            extra_notes="\n".join(alt_lines),
                        )

                self.root.after(0, lambda q=question, a=ui_ans: self._display_answer(q, a, save_history=True))
            except Exception as exc:
                self.root.after(
                    0,
                    lambda err=exc: (
                        self._set_busy(False),
                        self.index_status_lbl.configure(text=f"Hata: {err}", fg=COLORS["danger"]),
                        messagebox.showerror("Soru-Cevap Hatası", str(err)),
                    ),
                )

        threading.Thread(target=worker, daemon=True).start()

    def _display_answer(self, question: str, ui_ans: UIAnswer, save_history: bool = False) -> None:
        self._set_busy(False)
        self.index_status_lbl.configure(text="Soru yanıtlandı.", fg=COLORS["success"])

        if ui_ans.found:
            self.answer_lbl.configure(text=ui_ans.answer, fg="#F8FAFC")
            self.conf_lbl.configure(
                text=f"Model Güven Skoru: %{ui_ans.confidence_pct:.1f}",
                fg=COLORS["success"] if ui_ans.confidence_pct >= 25 else COLORS["warning"],
            )
            self.conf_bar.configure(value=min(100.0, max(0.0, ui_ans.confidence_pct)))
            self.source_badge.configure(text=f"Kaynak: {ui_ans.source_label}")
        else:
            self.answer_lbl.configure(
                text=ui_ans.raw_message or "Ders notlarında bu soruya yeterince güvenilir bir cevap bulunamadı.",
                fg=COLORS["warning"],
            )
            self.conf_lbl.configure(text="Model Güven Skoru: Eşik altı", fg=COLORS["warning"])
            self.conf_bar.configure(value=0)
            self.source_badge.configure(text="Kaynak: —")

        # Kaynak paragrafı yaz ve cevabı sarı neon ile vurgula
        self.source_text.configure(state=tk.NORMAL)
        self.source_text.delete("1.0", tk.END)
        if ui_ans.context_text:
            self.source_text.insert("1.0", ui_ans.context_text)
            if ui_ans.highlight_span:
                s, e = ui_ans.highlight_span
                if 0 <= s < e <= len(ui_ans.context_text):
                    self.source_text.tag_add("highlight", f"1.0+{s}c", f"1.0+{e}c")
                    self.source_text.see(f"1.0+{s}c")
            if ui_ans.extra_notes:
                self.source_text.insert(
                    tk.END,
                    f"\n\n{'─' * 52}\nDiğer İlgili Sonuçlar:\n{ui_ans.extra_notes}",
                )
        else:
            self.source_text.insert("1.0", ui_ans.extra_notes or "Görüntülenecek kaynak paragraf yok.")
        self.source_text.configure(state=tk.DISABLED)

        if save_history:
            self.history.insert(0, (question, ui_ans))
            preview = ui_ans.answer[:40] if ui_ans.found else "Cevap yok"
            self.history_listbox.insert(0, f"  {question[:42]}  →  {preview}")

    def _on_history_select(self, _event) -> None:
        sel = self.history_listbox.curselection()
        if not sel:
            return
        idx = int(sel[0])
        if 0 <= idx < len(self.history):
            q, ans = self.history[idx]
            self._fill_question(q)
            self._display_answer(q, ans, save_history=False)

    def _copy_answer(self) -> None:
        text = self.answer_lbl.cget("text")
        if text:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.index_status_lbl.configure(text="Cevap panoya kopyalandı.", fg=COLORS["success"])


def main() -> None:
    if "--selftest-offline" in sys.argv:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        out_path = os.path.join(_app_dir(), "offline_selftest_sonuc.txt")
        try:
            from not_asistani import DersNotuAsistani

            asistan = DersNotuAsistani(DEFAULT_LOCAL_MODEL)
            chunks = asistan.index_files([SAMPLE_PDF_PATH])
            best, _ = asistan.ask(
                "BERTurk modeli ne kadar büyüklükte bir derlem üzerinde eğitilmiştir?",
                min_confidence=0.04,
            )
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(
                    f"OK | chunks={chunks} | answer={best.answer if best else 'NONE'} | "
                    f"score={best.qa_score if best else 0:.4f} | page={best.page_number if best else 0}\n"
                )
        except Exception:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write("ERROR:\n" + traceback.format_exc())
        return

    if os.path.isdir(DEFAULT_LOCAL_MODEL):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    root = tk.Tk()
    DersNotuDesktopApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
