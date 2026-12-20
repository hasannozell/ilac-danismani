# 💊 İlaç Prospektüs Danışmanı (TİTCK RAG + Klinik Risk Analizi)

Türkiye İlaç ve Tıbbi Cihaz Kurumu (**TİTCK**) resmi **Kullanma Talimatı (KT)** belgelerine dayalı, Türkçe doğal dilde çalışan klinik ilaç danışmanı, çoklu ilaç etkileşim kontrolü, yan yana ilaç karşılaştırma ve muadil rehberi.

> ⚠️ **Tıbbi Sorumluluk Notu:** Bu uygulama yalnızca resmi TİTCK prospektüs metinlerine dayanan bilgilendirme amaçlı bir yapay zeka projesidir; tıbbi teşhis veya hekim/eczacı tavsiyesi yerine geçmez.

---

## ✨ Öne Çıkan Özellikler

- **Resmi TİTCK Veri Tabanı:** 1.441 benzersiz etken grubuna ait güncel Kullanma Talimatı (KT) ve 15.973 satırlık TİTCK marka kataloğu (`%68,1` birebir + tuz-normalize kapsam).
- **Hibrit RAG & Bölüm Niyeti Yönlendirmesi:**
  - **Yerel GPU modu:** ChromaDB + `paraphrase-multilingual-MiniLM-L12-v2` (42.974 parça) + BM25 benzeri kelime örtüşmesi.
  - **Bulut (Streamlit Cloud) hafif modu:** `torch` / `chromadb` gerektirmeyen bellek-içi BM25 + bölüm niyeti + eşanlam genişletme (`< 200 MB RAM`).
- **24 Farmakolojik Sınıf Köprüsü & Çoklu İlaç Etkileşim Matrisi:** 2–6 ilacı aynı anda seçip tüm ikili çiftleri **🔴 Yüksek Risk / 🟡 Dikkat / 🟢 Belirgin Uyarı Yok** seviyeleri ve resmi TİTCK KT alıntılarıyla inceler.
- **Türkçe Fonetik Yazım Hatası Toleransı:** `Apranaks → Apranax`, `Agumentin → Augmentin`, `Korsapin → Coraspin`, `Ventolyn → Ventolin` otomatik ve şeffaf düzeltme.
- **BERTurk v2 Klinik Risk Sınıflandırıcısı + Acil Kırmızı Bayrak Katmanı:** 1.441 KT ve hasta soruları ile yeniden eğitilmiş BERTurk v2 modeli.
- **Yan Yana İlaç Karşılaştırma & TİTCK Muadil Listesi:** İki ilacın etken madde, sınıf, kullanım, dozaj, gebelik/emzirme, yan etki ve saklama bilgilerini yan yana kıyaslar; seçilen ilacın tüm TİTCK muadillerini listeler.
- **Gemini Tarzı Arayüz (Koyu & Parlak Mod):** Sohbet geçmişi, hasta profili filtreleri, akıllı takip sorusu çipleri ve bulut/yerel LLM desteği (**Gemini API**, **Groq API**, **Yerel Ollama**, **Qwen2.5 LoRA**).

---

## 📊 Değerlendirme ve Benchmark Sonuçları

### 1. BERTurk v1 vs v2 (Görülmemiş İlaç Test Seti — 1.880 örnek)

| Model | Eğitim Verisi | Test Accuracy | Macro-F1 | Hasta Sorusu F1 |
| :--- | :--- | :---: | :---: | :---: |
| **BERTurk v1** | 13 ilaç / 1.301 prospektüs cümlesi | %58,5 | %59,0 | %48,3 |
| **BERTurk v2** | 1.441 KT / 12.200 dengeli örnek + hasta soruları | **%99,0** | **%99,0** | **%100,0** |

### 2. Uçtan Uca Otomatik Değerlendirme (40 Senaryo)

| Metrik | Sonuç |
| :--- | :---: |
| **Genel Başarı** | **40 / 40 (%100,0)** |
| **Retrieval Recall@4** | **%100,0 (33 / 33)** |
| **Retrieval MRR@4** | **0,965 – 1,000** |
| **Ortalama Sorgu Süresi (GPU)** | **~90 ms** |

Detaylı JSON raporları: `data/berturk_eval_metrics.json` ve `data/eval_report.json`.

---

## 🚀 Kurulum ve Çalıştırma

### 1. Streamlit Community Cloud'da Canlıya Alma (Önerilen)
1. Bu repoyu GitHub'a yükleyin.
2. [share.streamlit.io](https://share.streamlit.io) → **Create app** → Repo ve ana dosya olarak **`app/app.py`** seçin.
3. **Settings → Secrets** bölümüne ücretsiz bir API anahtarı ekleyin:
   ```toml
   GEMINI_API_KEY = "AIza..."
   # veya alternatif olarak:
   # GROQ_API_KEY = "gsk_..."
   ```
   *(API anahtarı eklenmese bile etkileşim kontrolü, ilaç rehberi, yan yana karşılaştırma ve ham prospektüs modu sorunsuz çalışır.)*

### 2. Yerel Bilgisayarda Tam GPU Modunda Çalıştırma
```bash
pip install -r requirements-local.txt
ollama pull qwen2.5:3b
streamlit run app/app.py
```

İsteğe bağlı veri yenileme ve test betikleri:
```bash
python scripts/fetch_titck_kt.py      # TİTCK kataloğunu ve KT PDF'lerini indirir
python scripts/ingest_titck.py        # PDF'leri ayrıştırır ve ChromaDB'ye indeksler
python scripts/train_berturk_v2.py    # BERTurk v2 risk sınıflandırıcısını eğitir
python scripts/evaluate_system.py     # 40 senaryoluk otomatik değerlendirmeyi çalıştırır
```

---

## 📁 Proje Yapısı

```text
ilac-danismani/
├── app/
│   ├── app.py                   # Gemini tarzı Streamlit arayüzü (Koyu/Parlak mod)
│   └── clinical_nlp.py          # Hibrit RAG, 24 farmakolojik sınıf, fuzzy, karşılaştırma
├── data/
│   ├── processed/
│   │   └── prospektusler.json.gz  # 1.441 işlenmiş resmi TİTCK KT (~4.5 MB)
│   ├── titck_catalog.json       # 15.973 satırlık TİTCK marka/etken kataloğu
│   ├── berturk_eval_metrics.json
│   └── eval_report.json
├── notebooks/
│   ├── 01_pdf_parser.ipynb
│   └── 02_model_training.ipynb
├── scripts/
│   ├── fetch_titck_kt.py
│   ├── ingest_titck.py
│   ├── train_berturk_v2.py
│   └── evaluate_system.py
├── requirements.txt             # Streamlit Community Cloud bağımlılıkları
└── requirements-local.txt       # Yerel GPU / eğitim bağımlılıkları
```
