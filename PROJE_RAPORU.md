# PROJE RAPORU: Türkçe Ders Notları Üzerinden Çıkarımsal Soru-Cevap (Extractive QA) Sistemi

**Ders:** *(Ders adını yazın)*  
**Hazırlayan:** *(Adınız Soyadınız — Öğrenci Numarası)*  
**Danışman / Öğretim Üyesi:** *(Hoca adını yazın)*  
**Tarih:** *(Teslim tarihini yazın)*

---

## 1. Özet

Bu projede, üniversite öğrencilerinin PDF veya düz metin (`.txt`) formatındaki Türkçe ders notlarını sisteme yükleyerek ders notu içeriği hakkında doğal dilde sorular sorabilmesini sağlayan bir **Türkçe Soru-Cevap (Question Answering) Asistanı** geliştirilmiştir. Sistem, yalnızca hazır bir sohbet modeli çağırmak yerine, Hugging Face `transformers` kütüphanesi kullanılarak Türkçe önceden eğitilmiş **BERTurk (`dbmdz/bert-base-turkish-cased`)** modelinin **TQuAD 2.0** (Turkish Question Answering Dataset) veri seti üzerinde ince ayar (fine-tuning) ile eğitilmesine dayanmaktadır.

Uzun PDF ders notlarının BERT modellerinin 512 token sınırını aşması problemini çözmek için sistem iki aşamalı bir **Mini-RAG (Retrieval-Augmented Extractive QA)** mimarisiyle tasarlanmıştır: İlk aşamada çok dilli cümle gömme modeli (`paraphrase-multilingual-MiniLM-L12-v2`) ve `FAISS` vektör indeksi ile soruya anlamsal olarak en yakın paragraflar getirilir; ikinci aşamada ise kendi eğittiğimiz BERTurk QA modeli bu paragraflar içinden cevabın tam başlangıç ve bitiş konumlarını bularak güven skoru ve sayfa kaynağı ile birlikte kullanıcıya sunar.

---

## 2. Giriş ve Problem Tanımı

Öğrenciler sınav dönemlerinde onlarca sayfalık PDF ders notları, slayt çıktıları ve özet metinler arasında belirli bir kavramı veya tanımı ararken ciddi zaman kaybetmektedir. Klasik `Ctrl+F` (anahtar kelime) araması, sorunun metindeki kelimelerle birebir aynı geçmediği durumlarda yetersiz kalmaktadır. Öte yandan genel amaçlı üretken dil modelleri (LLM), ders notunda geçmeyen bilgileri uydurarak (**halüsinasyon**) öğrencileri yanıltabilmektedir.

Bu projede geliştirilen **Çıkarımsal Soru-Cevap (Extractive QA)** yaklaşımı şu iki avantajı bir arada sunar:
1. **Halüsinasyonun Önlenmesi:** Cevap doğrudan öğrencinin yüklediği ders notu metninden seçilir.
2. **Kaynak Şeffaflığı:** Cevapla birlikte model güven skoru, kaynak dosya adı, sayfa numarası ve cevabın geçtiği paragraf vurgulanarak gösterilir.

---

## 3. Sistem Mimarisi

```mermaid
flowchart LR
    A["PDF / TXT Ders Notu"] --> B["Metin Çıkarma (pypdf)"]
    B --> C["Örtüşmeli Parçalama (220 kelime / 50 overlap)"]
    C --> D["Çok Dilli Embedding (MiniLM-L12-v2)"]
    D --> E["FAISS Vektör İndeksi"]
    F["Öğrenci Sorusu"] --> D
    E --> G["En Yakın Top-K Paragraf"]
    G --> H["Fine-Tune Edilmiş BERTurk QA Modeli"]
    F --> H
    H --> I["En Yüksek Skorlu Cevap + Güven Skoru + Sayfa Kaynağı"]
```

### 3.1. Eğitim Katmanı (Fine-Tuning)
* **Temel Model:** `dbmdz/bert-base-turkish-cased` (12 katman, 768 gizli boyut, 12 dikkat başlığı, ~110M parametre; 35 GB Türkçe derlem üzerinde ön eğitimli).
* **Veri Seti:** Türkçe Soru-Cevap veri seti (**TQuAD 2.0**, standart SQuAD formatında `context`, `question`, `answers`).
* **Kaydırmalı Pencere (Sliding Window):** Uzun bağlamların bilgi kaybı olmadan işlenmesi için `max_length = 384` ve `doc_stride = 128` kullanılmıştır.
* **Kayıp Fonksiyonu:** Başlangıç (`start_positions`) ve bitiş (`end_positions`) token sınıflandırması için ortalama Çapraz Entropi Kaybı (Cross-Entropy Loss):

$$\mathcal{L} = \frac{1}{2}\left(\mathcal{L}_{\text{start}} + \mathcal{L}_{\text{end}}\right)$$

### 3.2. Uygulama ve Arama Katmanı (Mini-RAG)
* **PDF/TXT İşleme:** `pypdf` ile sayfa numaraları korunarak metin çıkarılır, tireli satır bölünmeleri ve fazla boşluklar temizlenir.
* **Parçalama (Chunking):** Her sayfa 220 kelimelik ve 50 kelime örtüşmeli (overlap) parçalara ayrılır.
* **Semantik Arama:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` ile birim uzunluğa normalize edilen vektörler üzerinde `FAISS IndexFlatIP` (kosinüs benzerliği) kullanılarak en yakın `top_k = 4` paragraf seçilir.
* **Skor Birleştirme:** Her aday parça eğitilmiş BERTurk QA modeline verilir ve nihai sıralama skoru hesaplanır:

$$\text{Skor}_{\text{toplam}} = 0.75 \cdot \text{Skor}_{\text{QA}} + 0.25 \cdot \text{Skor}_{\text{benzerlik}}$$

* **Güven Eşiği:** En yüksek QA skoru belirlenen eşiğin (`0.08`) altındaysa sistem yanlış bilgi vermek yerine *"notlarda yeterince güvenilir cevap bulunamadı"* uyarısı döndürür.

---

## 4. Deneysel Kurulum ve Hiperparametreler

Model eğitimi Google Colab üzerinde **NVIDIA Tesla T4 GPU** kullanılarak Hugging Face `Trainer` API ile gerçekleştirilmiştir.

| Hiperparametre | Değer |
| --- | --- |
| Temel Model | `dbmdz/bert-base-turkish-cased` |
| Veri Seti | TQuAD 2.0 (`erdometo/tquad2` — 14.221 eğitim / 2.500 doğrulama) |
| Maksimum Dizi Uzunluğu (`max_length`) | 384 |
| Pencere Kaydırma (`doc_stride`) | 128 |
| Epoch Sayısı | 3 (Toplam 3.621 adım, ~19 dk 30 sn) |
| Öğrenme Oranı (`learning_rate`) | `3e-5` |
| Optimizasyon Algoritması | AdamW (`weight_decay = 0.01`, `warmup_steps = 100`) |
| Batch Boyutu (Train / Eval) | 16 / 32 |
| Karma Hassasiyet (Mixed Precision) | FP16 (`fp16=True`, NVIDIA Tesla T4 GPU) |

---

## 5. Değerlendirme Metrikleri ve Deney Sonuçları

Çıkarımsal soru-cevap başarımını ölçmek için Türkçe karakter normalizasyonu (`İ -> i`, `I -> ı`, noktalama ve fazla boşluk temizliği) uygulanarak iki standart metrik hesaplanmıştır:
* **Exact Match (EM):** Model tahmininin gerçek cevapla birebir eşleştiği örnek yüzdesi.
* **F1 Skoru:** Tahmin edilen ve gerçek cevaptaki kelimeler arasındaki kesinlik (precision) ve duyarlılık (recall) değerlerinin harmonik ortalaması.

### 5.1. Epoch Bazlı Eğitim ve Doğrulama Kaybı

| Epoch | Training Loss | Validation Loss | Not |
| :---: | :---: | :---: | --- |
| 1 | `0.9034` | `1.1985` | Hızlı yakınsama |
| **2** | **`0.5968`** | **`1.1897`** | **En iyi doğrulama kaybı (`load_best_model_at_end=True` ile seçildi)** |
| 3 | `0.4234` | `1.3061` | Eğitim kaybı düşerken doğrulama kaybı arttı (hafif overfitting başlangıcı) |

> **Akademik Analiz:** 2. epoch sonunda en düşük doğrulama kaybına (`1.1897`) ulaşılmış, 3. epoch'ta eğitim kaybı `0.4234` seviyesine inerken doğrulama kaybının `1.3061` değerine yükselmesiyle aşırı öğrenme (overfitting) eğilimi başlamıştır. `load_best_model_at_end=True` stratejisi sayesinde 2. epoch ağırlıkları otomatik olarak nihai model (`./egitilmis_turkce_qa_model`) olarak kaydedilmiştir.

### 5.2. Nihai Doğrulama Metrikleri (2.500 Örnek — TQuAD 2.0)

| Model | Veri Seti | En İyi Epoch | Exact Match (EM %) | F1 Skoru (%) | En İyi Eval Loss |
| --- | --- | :---: | :---: | :---: | :---: |
| `dbmdz/bert-base-turkish-cased` | TQuAD 2.0 (`erdometo/tquad2`) | 2 | **%52.72** | **%72.62** | **1.1897** |

### 5.3. Doğrulama Setinden Gerçek Model Tahminleri

| # | Soru | Gerçek Cevap | Eğitilmiş Model Tahmini |
| :---: | --- | --- | --- |
| 1 | Sencer Divitçioğlu ne zaman Türkiye'ye dönerek İstanbul Üniversitesi İktisat Fakültesi'nde öğretim üyesi olarak çalıştı? | `1957'de` | `1957'de` |
| 2 | Celâlî isyanları Osmanlı yönetimindeki nerede çıkmıştır? | `Anadolu'da` | `Anadolu'da` |
| 3 | İbrahim Müteferrika neden Avrupa'nın değişik yerlerinde kitaplarını satmaya çalıştı? | `satış adetleri çok düşük kaldığından` | `satış adetleri çok düşük kaldığından` |
| 4 | Hangi grup Victoria anayasasını değiştirebilir? | `Victoria Parlamentosu` | `Victoria Parlamentosu` |
| 5 | Yunanistan bağımsız olunca Mora da nereye katıldı? | `Yunanistan'a` | `Yunanistan'a` |

> **Eğitim Grafiği:** `egitim_loss_grafigi.png`  
> ![BERTurk Eğitim ve Doğrulama Kayıp Grafiği](egitim_loss_grafigi.png)

### 5.4. Karşılaştırmalı Deney Sonuçları (`02_colab_model_karsilastirma.ipynb` — İsteğe Bağlı)
*(İkinci notebook'u çalıştırırsanız `model_karsilastirma.csv` değerlerini ve `model_karsilastirma_grafigi.png` grafiğini buraya ekleyebilirsiniz.)*

| Model | Tür | Exact Match (EM %) | F1 Skoru (%) | Eval Loss | Eğitim Süresi (dk) |
| --- | --- | --- | --- | --- | --- |
| BERTurk (`dbmdz/bert-base-turkish-cased`) | Türkçe (Monolingual) | %52.72 | %72.62 | 1.1897 | 19.5 |
| XLM-RoBERTa (`xlm-roberta-base`) | Çok Dilli (Multilingual) | *(İsteğe bağlı deney)* | *(İsteğe bağlı deney)* | *(Loss)* | *(dk)* |

---

## 6. Örnek Uygulama Çıktıları (Gerçek Canlı Gradio Demo Testi)

Geliştirilen sistem, 3 sayfalık `ornek_ders_notu.pdf` (Makine Öğrenmesi & Doğal Dil İşleme ders notu) üzerinde canlı Gradio arayüzü aracılığıyla test edilmiştir (`Toplam 3 metin parçası indekslendi`).

| # | Öğrenci Sorusu | Eğitilmiş Model Cevabı | Güven Skoru | Kaynak Sayfa | Değerlendirme |
| :---: | --- | --- | :---: | :---: | --- |
| 1 | BERTurk modeli ne kadar büyüklükte bir derlem üzerinde eğitilmiştir? | `35 GB` | %61.9 | Sayfa 3 | Tam Doğru |
| 2 | Transformer mimarisi hangi yıl tanıtılmıştır? | `2017 yılında` | %46.5 | Sayfa 3 | Tam Doğru |
| 3 | Osmanlı İmparatorluğu ne zaman kuruldu? *(Notta olmayan kontrol sorusu)* | *Ders notlarında bu soruya yeterince güvenilir bir cevap bulunamadı.* | Eşik altı | — | Halüsinasyon Engellendi |
| 4 | Aşırı öğrenmeyi önlemek için hangi yöntemler kullanılır? *(Eşik: 0.01)* | `veri artırma (data augmentation), Dropout katmanı kullanma, erken durdurma (Early Stopping) ve L1/L2 düzenlileştirme` | %4.5 | Sayfa 2 | Tam Doğru (Uzun Liste) |

> **Önemli Gözlem:** Kısa olgusal cevaplarda (`35 GB`, `2017 yılında`) model güven skoru `%46–62` bandında yüksek çıkarken, birden fazla madde içeren uzun liste cevaplarında başlangıç/bitiş olasılığı birkaç olası bitiş noktasına bölündüğünden güven skoru daha düşük (`%4.5`) hesaplanmaktadır. Arayüzdeki **Minimum Güven Eşiği** kaydırıcısı kullanıcının bu dengeyi anlık ayarlayabilmesini sağlar.

> **Canlı Demo Ekran Görüntüsü:** `gradio_canli_demo.png`  
> ![Gradio Canlı Demo Ekran Görüntüsü](gradio_canli_demo.png)

---

## 7. Tartışma, Sınırlılıklar ve Gelecek Çalışmalar

* **Güçlü Yönler:** Halüsinasyon riski düşüktür; sayfa ve paragraf kaynağı gösterdiği için öğrenciler cevabı doğrulayabilir. Ücretsiz T4 GPU üzerinde hızlı eğitilebilir ve CPU üzerinde dahi saniyeler içinde yanıt verir.
* **Sınırlılıklar:** Taranmış görüntü (resim tabanlı) PDF'lerde OCR (ör. Tesseract) eklenmeden metin çıkarılamaz. Ayrıca çıkarımsal QA modelleri birden fazla sayfadaki bilgiyi sentezleyip uzun özet paragrafları yazmak yerine metindeki mevcut ifadeyi döndürür.
* **Gelecek Çalışmalar:** OCR desteği eklenmesi, hibrit arama (BM25 + FAISS) ile teknik terim eşleşmesinin güçlendirilmesi ve üretken özetleme (LoRA ile Türkçe LLM) seçeneğinin ikinci mod olarak sisteme entegre edilmesi planlanabilir.

---

## 8. Kaynakça

1. Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL-HLT.
2. Schweter, S. (2020). *BERTurk — BERT models for Turkish*. Zenodo / Hugging Face (`dbmdz/bert-base-turkish-cased`).
3. Soygazi, F., Çiftçi, O., Kök, U., & Cengiz, S. (2021). *THQuAD / TQuAD: Turkish Question Answering Datasets*.
4. Wolf, T. et al. (2020). *Transformers: State-of-the-Art Natural Language Processing*. EMNLP.
5. Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP.
6. Johnson, J., Douze, M., & Jégou, H. (2019). *Billion-scale similarity search with GPUs (FAISS)*. IEEE Transactions on Big Data.
