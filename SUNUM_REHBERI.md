# SUNUM REHBERİ VE HOCA SORULARINA HAZIR CEVAPLAR

Bu rehber, projenizi PowerPoint / Google Slides sunumuna dönüştürürken kullanabileceğiniz **10 slaytlık akışı**, **canlı demo senaryosunu** ve **hocanın sorabileceği teknik sorulara net cevapları** içerir.

---

## 10 Slaytlık Sunum Planı

1. **Slayt 1 — Kapak:** Proje Başlığı (*"Türkçe Ders Notları İçin Fine-Tune Edilmiş BERTurk Tabanlı Soru-Cevap Asistanı"*), Adınız, Ders Adı.
2. **Slayt 2 — Problem ve Motivasyon:** Öğrencilerin uzun PDF notlarında bilgi ararken yaşadığı zorluklar; klasik `Ctrl+F` aramasının anlamsal eksikleri ve genel LLM'lerin halüsinasyon (uydurma) riski.
3. **Slayt 3 — Proje Hedefi ve Yaklaşım:** Hazır API kullanmak yerine **Hugging Face'ten kendi Türkçe QA modelimizi eğitmek** + PDF okuma ve semantik arama (Mini-RAG) ile gerçek bir ürün çıkarmak.
4. **Slayt 4 — Sistem Mimarisi:** `PROJE_RAPORU.md` içindeki mimari akış diyagramı (PDF → Chunking → MiniLM Embedding + FAISS → Kendi Eğittiğimiz BERTurk QA → Cevap + Sayfa Kaynağı).
5. **Slayt 5 — Veri Seti ve Ön İşleme:** TQuAD 2.0 veri seti yapısı (`context`, `question`, `answers`), BERT'in 512 token sınırı nedeniyle uygulanan **Sliding Window** (`max_length=384`, `doc_stride=128`).
6. **Slayt 6 — Model Eğitimi (Fine-Tuning):** `dbmdz/bert-base-turkish-cased`, Google Colab T4 GPU, Hugging Face `Trainer`, FP16, `lr=3e-5`, 3 epoch.
7. **Slayt 7 — Değerlendirme Sonuçları ve Grafik:** Exact Match (EM) & F1 Skoru sonuçları + `egitim_loss_grafigi.png` (ve yaptıysanız BERTurk vs XLM-RoBERTa karşılaştırma grafiği `model_karsilastirma_grafigi.png`).
8. **Slayt 8 — Canlı Demo:** Colab'daki Gradio linkini açıp `ornek_ders_notu.pdf` (veya hocanın verdiği bir PDF) yükleyip canlı 2–3 soru sorma.
9. **Slayt 9 — Sınırlılıklar ve Gelecek Çalışmalar:** Resim tabanlı PDF'ler için OCR ihtiyacı, BM25 + FAISS hibrit arama, ileride LoRA ile özetleyici mod eklenmesi.
10. **Slayt 10 — Teşekkür ve Sorular:** GitHub/Colab/Hugging Face linkleri.

---

## Canlı Demo Akışı (2 Dakikada Etkileyici Sunum)

1. Sunumdan **20 dakika önce** Colab'da `01_colab_egitim_ve_demo.ipynb` çalıştırılmış olsun (ya da önceden Drive'a kaydettiğiniz modeli hızlıca yükleyip Adım 7 ve Adım 8'i çalıştırın).
2. Gradio arayüzüne **`ornek_ders_notu.pdf`** dosyasını sürükleyip **"Notları İşle"** butonuna basın.
3. Sırayla şu 3 soruyu sorun (farklı sayfalardan geldiğini gösterin):
   * *"Aşırı öğrenmeyi önlemek için hangi yöntemler kullanılır?"* → Sayfa 2'den doğru cevabı ve vurgulanan paragrafı gösterir.
   * *"Transformer mimarisi hangi yıl tanıtılmıştır?"* → Sayfa 3'ten `2017` cevabını gösterir.
   * *"Osmanlı İmparatorluğu ne zaman kuruldu?"* (Ders notunda **olmayan** bir soru!) → Güven eşiği sayesinde sistemin uydurmadığını, uyarı verdiğini gösterin! *(Hocalar bu kontrol testini çok beğenir.)*

---

## Hocanın Sorabileceği 8 Teknik Soru ve Hazır Cevaplar

**1. "Burada gerçekten model eğittin mi, yoksa sadece hazır RAG mı yaptın?"**  
> Evet, `dbmdz/bert-base-turkish-cased` temel dil modelini (sadece dil anlayan, soru-cevap başlığı rastgele başlatılmış bir model) Hugging Face `Trainer` ile TQuAD 2.0 veri seti üzerinde 3 epoch boyunca fine-tune ettim. Eğitim/doğrulama loss grafiği ile EM ve F1 skorlarını doğrudan bu eğitimden elde ettim. RAG katmanını ise eğittiğim modelin 512 token sınırını aşıp onlarca sayfalık PDF'lerde çalışabilmesi için ekledim.

**2. "Neden GPT/LLM yerine Extractive QA (BERTurk) seçtin?"**  
> Ders notu asistanında öğrencinin sınavda yanlış bilgi öğrenmemesi için halüsinasyonun olmaması çok kritik. Extractive QA cevabı doğrudan öğrencinin yüklediği metnin içinden başlangıç-bitiş indeksiyle çektiği için uydurma yapmaz, güven skoru ve sayfa numarası verebilir ve ücretsiz Colab GPU'sunda 10–15 dakikada eğitilebilir.

**3. "PDF çok uzunsa BERT 512 token sınırına takılmıyor mu?"**  
> Bunu iki yerde çözdüm: Eğitimde `max_length=384` ve `doc_stride=128` ile kaydırmalı pencere (sliding window) kullandım. Uygulamada ise PDF'leri 220 kelimelik ve 50 kelime örtüşmeli (overlap) parçalara bölüp FAISS ile sadece soruya en yakın 4 paragrafı modele gönderiyorum.

**4. "Neden parçalarda overlap (örtüşme) koydun?"**  
> Eğer bir sorunun cevabı tam iki parçanın sınırına denk gelirse bölünüp kaybolabilir. 50 kelimelik örtüşme sayesinde sınır cümleleri her iki parçada da korunur.

**5. "Exact Match (EM) ile F1 Skoru arasındaki fark nedir?"**  
> Exact Match çok katıdır; model "2017 yılında" deyip gerçek cevap "2017" ise EM 0 verir. F1 skoru ise kelime bazlı örtüşmeye bakar (kesinlik ve duyarlılığın harmonik ortalaması), bu yüzden kısmen doğru cevapları da adil şekilde ölçer. Ayrıca Türkçe'de `İ/i` ve `I/ı` harflerini özel olarak normalize ettim.

**6. "Modelin hiç bilmediği / notta olmayan bir soru sorulursa ne oluyor?"**  
> Uygulama katmanında bir minimum güven eşiği (`min_confidence`) tanımladım. Modelin softmax olasılık skoru bu eşiğin altında kalırsa sistem alakasız bir kelime döndürmek yerine kullanıcıya *"ders notlarında yeterince güvenilir cevap bulunamadı"* bilgisini veriyor.

**7. "Neden `bert-base-turkish-cased` (büyük/küçük harf duyarlı) seçtin?"**  
> Ders notlarında özel isimler, kısaltmalar (PCA, RNN, BERT, L1/L2, TCP/IP) ve cümle başları büyük harfle başlar. `cased` model bu ipuçlarını koruduğu için soru-cevap görevinde genellikle `uncased` modele göre daha yüksek F1 verir.

**8. "Taranmış fotoğraf şeklindeki PDF ders notlarını da okuyabiliyor mu?"**  
> Şu anki sürüm metin katmanı içeren dijital PDF ve `.txt` dosyalarını okuyor. Taranmış (görüntü) PDF'ler için sisteme ön işleme adımı olarak OCR (örneğin Tesseract veya EasyOCR) eklenerek kolayca genişletilebilir.
