# Türkçe Ders Notu Soru-Cevap Asistanı (BERTurk Fine-Tuning + Mini-RAG)

Öğrencilerin PDF veya metin (`.txt`) formatındaki Türkçe ders notlarını yükleyip not içeriğiyle ilgili sorular sorabildiği, **Hugging Face `Trainer` ile fine-tune edilmiş** çıkarımsal soru-cevap (Extractive Question Answering) projesidir.

## Proje Mimarisi

1. **Model Eğitimi (Fine-Tuning — Google Colab T4 GPU):**
   - **Temel Model:** `dbmdz/bert-base-turkish-cased` (BERTurk)
   - **Veri Seti:** Türkçe Soru-Cevap veri seti (**TQuAD 2.0** — otomatik yedek: `boun-tabi/squad_tr` / `google/xquad`)
   - **Görev:** Extractive Question Answering (`AutoModelForQuestionAnswering`) — verilen bağlam içinde cevabın başlangıç ve bitiş token konumlarını tahmin eder.
   - **Değerlendirme Metrikleri:** Türkçe karakter normalizasyonlu **Exact Match (EM)** ve **F1 Skoru** + Eğitim/Doğrulama Kayıp (Loss) grafiği.
2. **Ders Notu Arama ve Cevaplama (Mini-RAG Pipeline):**
   - `pypdf` ile PDF sayfalarından metin çıkarılır ve örtüşmeli parçalara (chunk) bölünür.
   - `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` + `FAISS` ile soruya en yakın paragraflar bulunur.
   - Bulunan paragraflar **kendi eğittiğimiz BERTurk QA modeline** verilir; en yüksek güven skorlu cevap, sayfa numarası ve vurgulanan kaynak paragraf ekranda gösterilir.
3. **Web Arayüzü:**
   - `Gradio` ile hem Google Colab içinde canlı link (`share=True`) hem de yerel bilgisayarda (`app.py`) çalışan kullanıcı arayüzü.

---

## Eğitim Sonuçları (Google Colab — NVIDIA Tesla T4 GPU)

`dbmdz/bert-base-turkish-cased` (BERTurk) modeli, **TQuAD 2.0** (`erdometo/tquad2` — 14.221 eğitim / 2.500 doğrulama örneği) üzerinde 3 epoch (3.621 adım, ~19 dk 30 sn) fine-tune edilmiştir. En düşük doğrulama kaybı 2. epoch sonunda elde edildiği için (`load_best_model_at_end=True`) nihai model olarak Epoch 2 ağırlıkları kaydedilmiştir.

| Metrik | Değer |
| --- | --- |
| **Exact Match (EM)** | **%52.72** |
| **F1 Skoru** | **%72.62** |
| **En İyi Validation Loss (Epoch 2)** | **1.1897** |

### Eğitim ve Doğrulama Kayıp Grafiği
![BERTurk Eğitim ve Doğrulama Kayıp Grafiği](egitim_loss_grafigi.png)

### Canlı Gradio Arayüzü (PDF Testi)
![Gradio Canlı Demo](gradio_canli_demo.png)

---

## Dosya Yapısı

| Dosya | Açıklama |
| --- | --- |
| `01_colab_egitim_ve_demo.ipynb` | Google Colab'da tüm eğitim, değerlendirme, grafik ve canlı Gradio demo adımlarını içeren ana notebook |
| `02_colab_model_karsilastirma.ipynb` | Ek akademik deney: BERTurk vs XLM-RoBERTa karşılaştırma tablosu ve grafiği üreten Colab notebook |
| `not_asistani.py` | PDF/TXT okuma, parçalama, semantik arama ve QA tahmin çekirdek modülü |
| `desktop_app.py` | Modern koyu temalı Windows masaüstü uygulaması (Colab Online + Yerel Offline çift mod) |
| `baslat_masaustu.bat` | Masaüstü uygulamasını Windows'ta çift tıklayarak açan başlatıcı |
| `exe_olustur.bat` | PyInstaller ile bağımsız `TurkceDersNotuAsistani.exe` oluşturma betiği |
| `app.py` | Eğitilmiş modeli yerel bilgisayarda çalıştırmak için Gradio web uygulaması |
| `ornek_ders_notu.pdf` | Canlı demo ve test için 3 sayfalık Türkçe örnek PDF ders notu |
| `ornek_ders_notu.txt` | Düz metin formatında örnek Türkçe ders notu |
| `PROJE_RAPORU.md` | Hocaya teslim için hazırlanmış tam akademik proje raporu taslağı |
| `SUNUM_REHBERI.md` | 10 slaytlık sunum planı, canlı demo senaryosu ve olası hoca sorularına hazır cevaplar |
| `test_not_asistani.py` | PDF okuma, Türkçe karakter koruması, parçalama ve vurgulama için otomatik birim testleri |
| `requirements.txt` | Yerel kurulum için Python paket bağımlılıkları |

---

## Hızlı Başlangıç (Google Colab — Önerilen)

1. [Google Colab](https://colab.research.google.com/) sitesini açın ve **`01_colab_egitim_ve_demo.ipynb`** dosyasını yükleyin (*Dosya → Not defteri yükle*).
2. Üst menüden **Çalışma Zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçeneğini aktif edin.
3. Hücreleri sırasıyla yukarıdan aşağıya çalıştırın:
   - Eğitim ücretsiz T4 GPU'da yaklaşık **10–15 dakika** sürer.
   - Eğitim sonunda **Exact Match (EM)**, **F1 Skoru** ve **`egitim_loss_grafigi.png`** grafiği otomatik üretilir.
   - Son hücreyi çalıştırdığınızda herkese açık bir **Gradio demo linki** (`https://xxxx.gradio.live`) oluşur. Sunumda doğrudan bu link üzerinden PDF yükleyip soru sorabilirsiniz.
4. İsterseniz Adım 6 hücresinden `egitilmis_turkce_qa_model.zip` dosyasını bilgisayarınıza indirin veya Hugging Face hesabınıza yükleyin.

---

## Masaüstü Uygulaması (Windows)

Doğrudan masaüstü penceresi olarak kullanmak için `baslat_masaustu.bat` dosyasına çift tıklayın veya terminalden çalıştırın:

```bash
python desktop_app.py
```

* **Colab Canlı Sunucu (Online) Modu:** Bilgisayarınızda PyTorch/GPU kurulu olmasa bile Google Colab'daki Gradio linkinizi yapıştırarak eğittiğiniz BERTurk modelini doğrudan masaüstü uygulamasından kullanabilirsiniz.
* **Yerel Model (Offline) Modu:** Colab'dan indirdiğiniz `egitilmis_turkce_qa_model.zip` arşivini bu klasöre `egitilmis_turkce_qa_model/` adıyla çıkarıp `pip install -r requirements.txt` kurduğunuzda tamamen internetsiz çalışır.
* **Tek Dosya `.exe` Oluşturma:** `exe_olustur.bat` dosyasını çalıştırarak `dist/TurkceDersNotuAsistani.exe` üretebilirsiniz.

---

## Yerel Web Arayüzü (İsteğe Bağlı)

Colab'dan indirdiğiniz `egitilmis_turkce_qa_model.zip` dosyasını bu klasöre `egitilmis_turkce_qa_model/` adıyla çıkardıktan sonra:

```bash
pip install -r requirements.txt
python app.py
```

Tarayıcıda açılan adrese giderek `ornek_ders_notu.txt` veya kendi PDF ders notlarınızı yükleyip test edebilirsiniz.

---

## Sunum ve Rapor İçin İpuçları

- **Veri Seti ve Ön İşleme:** Uzun metinlerin BERT'in 512 token sınırını aşmaması için *sliding window* (`max_length=384`, `doc_stride=128`) kullandığınızı vurgulayın.
- **Akademik Metrikler:** Notebook'un ürettiği **EM**, **F1** skorlarını ve `egitim_loss_grafigi.png` grafiğini mutlaka raporunuza ekleyin.
- **Halüsinasyon Önleme:** Çıkarımsal (extractive) QA modeli cevabı doğrudan öğrencinin notundan seçtiği için uydurma bilgi üretmez ve sayfa/paragraf kaynağı gösterebilir.
- **Ek Karşılaştırma (İsteğe Bağlı):** Notebook'taki `MODEL_NAME` değişkenini `xlm-roberta-base` yapıp ikinci bir deney alarak BERTurk ile F1/EM karşılaştırma tablosu oluşturabilirsiniz.
