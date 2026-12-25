"""Bitirme projesi sunumu için 17 sayfalık 16:9 görsel sunum ve konuşma rehberi PDF üreticisi.

Chrome headless (--print-to-pdf) kullanarak tüm bilimsel grafikleri ve canlı ekran görüntülerini
base64 olarak gömer; rapor/Sunum_Rehberi_Ilac_Prospektus_Danismani.pdf dosyasını üretir.
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAPOR_DIR = BASE_DIR / "rapor"
IMG_DIR = RAPOR_DIR / "gorseller"
HTML_OUT = RAPOR_DIR / "_sunum_rehberi.html"
PDF_OUT = RAPOR_DIR / "Sunum_Rehberi_Ilac_Prospektus_Danismani.pdf"
GITHUB_URL = "https://github.com/hasanozell/ilac-danismani"

CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
if not Path(CHROME_PATH).exists():
    CHROME_PATH = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

BERT = json.loads((BASE_DIR / "data" / "berturk_eval_metrics.json").read_text(encoding="utf-8"))
EVAL = json.loads((BASE_DIR / "data" / "eval_report.json").read_text(encoding="utf-8"))


def img_b64(filename: str) -> str:
    p = IMG_DIR / filename
    data = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def build_html() -> str:
    dq = EVAL["data_quality"]
    v1 = BERT["v1_test"]
    v2 = BERT["v2_test"]
    ir = EVAL["ir_metrics"]

    imgs = {
        "mimari": img_b64("sekil_01_sistem_mimarisi.png"),
        "veri": img_b64("sekil_02_veri_seti_dagilimi.png"),
        "bert_bar": img_b64("sekil_03_berturk_v1_vs_v2.png"),
        "bert_cm": img_b64("sekil_04_berturk_confusion_matrix.png"),
        "eval_bar": img_b64("sekil_05_sistem_degerlendirme.png"),
        "ekran1": img_b64("ekran_01_ana_ekran_koyu.png"),
        "ekran2": img_b64("ekran_02_sohbet_etkilesim.png"),
        "ekran3": img_b64("ekran_03_ilac_karsilastirma.png"),
        "ekran4": img_b64("ekran_04_coklu_etkilesim_matrisi.png"),
        "ekran5": img_b64("ekran_05_ilac_rehberi_parlak.png"),
    }

    total_slides = 17

    def slide_footer(num: int, note: str) -> str:
        return f"""
        <div class="slide-footer">
          <div class="speaker-note"><span class="mic-tag">HOCAYA VURGU</span> {note}</div>
          <div class="page-num">{num} / {total_slides}</div>
        </div>
        """

    html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>İlaç Prospektüs Danışmanı — Sunum ve Konuşma Rehberi</title>
<style>
  @page {{
    size: 338.67mm 190.5mm;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}
  body {{
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, Arial, sans-serif;
    background: #ffffff;
    color: #0f172a;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
  }}
  .slide {{
    width: 338.67mm;
    height: 190.5mm;
    position: relative;
    overflow: hidden;
    page-break-after: always;
    break-after: page;
    background: #f8fafc;
    display: flex;
    flex-direction: column;
  }}
  .slide:last-child {{
    page-break-after: auto;
    break-after: auto;
  }}

  /* Kapak Slaytı */
  .slide.cover {{
    background: linear-gradient(135deg, #0b132b 0%, #162447 52%, #1d4ed8 100%);
    color: #f8fafc;
    padding: 18mm 20mm 14mm 20mm;
    justify-content: space-between;
  }}
  .cover-badge {{
    display: inline-block;
    background: rgba(59, 130, 246, 0.25);
    border: 1px solid rgba(147, 197, 253, 0.45);
    color: #bfdbfe;
    padding: 6px 16px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
  }}
  .cover-title {{
    font-size: 38px;
    line-height: 1.18;
    font-weight: 800;
    margin-top: 14px;
    max-width: 92%;
    color: #ffffff;
  }}
  .cover-sub {{
    font-size: 18px;
    line-height: 1.5;
    color: #cbd5e1;
    margin-top: 14px;
    max-width: 82%;
  }}
  .cover-kpis {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 12px;
    margin-top: 22px;
  }}
  .kpi-box {{
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 12px;
    padding: 14px 14px;
  }}
  .kpi-val {{
    font-size: 26px;
    font-weight: 800;
    color: #60a5fa;
  }}
  .kpi-lbl {{
    font-size: 12px;
    color: #e2e8f0;
    margin-top: 4px;
    line-height: 1.3;
  }}
  .cover-bottom {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    border-top: 1px solid rgba(255, 255, 255, 0.18);
    padding-top: 12px;
    font-size: 14px;
    color: #cbd5e1;
  }}
  .cover-bottom strong {{
    color: #ffffff;
  }}

  /* Standart Slayt Üst Bar */
  .slide-header {{
    background: #ffffff;
    border-bottom: 2px solid #e2e8f0;
    padding: 9mm 14mm 5.5mm 14mm;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
  }}
  .slide-kicker {{
    font-size: 11px;
    font-weight: 700;
    color: #2563eb;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 3px;
  }}
  .slide-title {{
    font-size: 24px;
    font-weight: 800;
    color: #0f172a;
    line-height: 1.15;
  }}
  .slide-chip {{
    font-size: 11.5px;
    font-weight: 600;
    background: #eff6ff;
    color: #1d4ed8;
    border: 1px solid #bfdbfe;
    padding: 4px 12px;
    border-radius: 999px;
    white-space: nowrap;
  }}

  /* İçerik Gövdesi */
  .slide-body {{
    flex: 1;
    padding: 6.5mm 14mm 4mm 14mm;
    display: flex;
    flex-direction: column;
    gap: 10px;
    overflow: hidden;
  }}

  /* Alt Konuşmacı Notu Çubuğu */
  .slide-footer {{
    background: #0f172a;
    color: #e2e8f0;
    padding: 3.5mm 14mm;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 14px;
    min-height: 13mm;
  }}
  .speaker-note {{
    font-size: 11.5px;
    line-height: 1.35;
    color: #e2e8f0;
  }}
  .mic-tag {{
    display: inline-block;
    background: #2563eb;
    color: #ffffff;
    font-size: 9.5px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 4px;
    margin-right: 6px;
    letter-spacing: 0.04em;
    vertical-align: middle;
  }}
  .page-num {{
    font-size: 12px;
    font-weight: 700;
    color: #94a3b8;
    white-space: nowrap;
  }}

  /* Grid ve Kartlar */
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .grid-2-wide {{ display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 14px; }}
  .grid-2-right {{ display: grid; grid-template-columns: 0.85fr 1.15fr; gap: 14px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }}

  .card {{
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 12px 14px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
  }}
  .card.blue {{ background: #eff6ff; border-color: #bfdbfe; }}
  .card.green {{ background: #f0fdf4; border-color: #bbf7d0; }}
  .card.amber {{ background: #fffbeb; border-color: #fde68a; }}
  .card.red {{ background: #fef2f2; border-color: #fecaca; }}
  .card.dark {{ background: #1e293b; border-color: #334155; color: #f1f5f9; }}

  .card h3 {{
    font-size: 14.5px;
    font-weight: 700;
    color: #1e3a8a;
    margin-bottom: 6px;
  }}
  .card.red h3 {{ color: #991b1b; }}
  .card.green h3 {{ color: #166534; }}
  .card.amber h3 {{ color: #92400e; }}
  .card.dark h3 {{ color: #93c5fd; }}

  .card p, .card li {{
    font-size: 12.2px;
    line-height: 1.42;
    color: #334155;
  }}
  .card.dark p, .card.dark li {{ color: #cbd5e1; }}
  .card ul {{
    padding-left: 16px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}

  /* Tablolar */
  table {{
    width: 100%;
    border-collapse: collapse;
    background: #ffffff;
    border-radius: 8px;
    overflow: hidden;
    font-size: 11.4px;
    border: 1px solid #cbd5e1;
  }}
  th {{
    background: #1e3a8a;
    color: #ffffff;
    text-align: left;
    padding: 7px 9px;
    font-weight: 700;
  }}
  td {{
    padding: 6px 9px;
    border-bottom: 1px solid #e2e8f0;
    color: #1e293b;
    vertical-align: top;
    line-height: 1.35;
  }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  tr.hl td {{ background: #eff6ff; font-weight: 700; color: #1e3a8a; }}

  /* Görsel Çerçeve */
  .img-box {{
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 10px;
    padding: 6px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    overflow: hidden;
  }}
  .img-box img {{
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
    border-radius: 6px;
  }}
  .img-cap {{
    font-size: 10.5px;
    color: #475569;
    margin-top: 4px;
    text-align: center;
    font-weight: 600;
  }}

  /* Rozetler & Kod */
  code {{
    font-family: Consolas, 'Courier New', monospace;
    font-size: 11px;
    background: #f1f5f9;
    color: #0f172a;
    padding: 1px 5px;
    border-radius: 4px;
    border: 1px solid #e2e8f0;
  }}
  .tag {{
    display: inline-block;
    font-size: 10.5px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    background: #dbeafe;
    color: #1e40af;
    margin-right: 4px;
  }}
  .tag.g {{ background: #dcfce7; color: #166534; }}
  .tag.r {{ background: #fee2e2; color: #991b1b; }}
  .tag.a {{ background: #fef3c7; color: #92400e; }}

  /* Adım Akış Kutuları */
  .step-row {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 9px;
  }}
  .step-card {{
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-top: 4px solid #2563eb;
    border-radius: 9px;
    padding: 10px 10px;
  }}
  .step-num {{
    font-size: 10.5px;
    font-weight: 800;
    color: #2563eb;
    text-transform: uppercase;
    margin-bottom: 3px;
  }}
  .step-title {{
    font-size: 13px;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 5px;
  }}
  .step-card p {{
    font-size: 11.2px;
    line-height: 1.38;
    color: #334155;
  }}

  /* Soru-Cevap Kartları */
  .qa-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }}
  .qa-card {{
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-left: 4px solid #2563eb;
    border-radius: 8px;
    padding: 8px 11px;
  }}
  .qa-q {{
    font-size: 12px;
    font-weight: 800;
    color: #1e3a8a;
    margin-bottom: 3px;
  }}
  .qa-a {{
    font-size: 11.1px;
    line-height: 1.36;
    color: #334155;
  }}

  .metric-strip {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }}
  .m-card {{
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 9px;
    padding: 9px 12px;
    text-align: center;
  }}
  .m-val {{
    font-size: 22px;
    font-weight: 800;
    color: #1d4ed8;
  }}
  .m-lbl {{
    font-size: 11px;
    color: #475569;
    margin-top: 2px;
  }}
</style>
</head>
<body>

<!-- ==================== SLAYT 1: KAPAK ==================== -->
<section class="slide cover">
  <div>
    <div class="cover-badge">Bitirme Projesi Sunum ve Konuşma Rehberi</div>
    <h1 class="cover-title">Resmi TİTCK Prospektüslerine Dayalı Hibrit RAG, Farmakolojik Sınıf Köprüsü ve BERTurk Tabanlı Türkçe Klinik İlaç Danışmanı</h1>
    <p class="cover-sub">
      Türkiye'de ruhsatlı ilaçların resmi Kullanma Talimatlarını (KT) doğal Türkçe sohbet, çoklu ilaç etkileşim matrisi, yan yana karşılaştırma ve klinik risk sınıflandırmasıyla birleştiren uçtan uca yapay zeka sistemi.
    </p>
    <div class="cover-kpis">
      <div class="kpi-box"><div class="kpi-val">{f"{dq['db_drugs']:,}".replace(',', '.')}</div><div class="kpi-lbl">Temiz Resmi TİTCK<br>Kullanma Talimatı PDF</div></div>
      <div class="kpi-box"><div class="kpi-val">{f"{dq['chroma_chunks']:,}".replace(',', '.')}</div><div class="kpi-lbl">İndekslenmiş Yapısal<br>Prospektüs Parçası</div></div>
      <div class="kpi-box"><div class="kpi-val">%{f"{v2['macro_f1']*100:.1f}".replace('.', ',')}</div><div class="kpi-lbl">BERTurk v2 Macro-F1<br>(v1: %{f"{v1['macro_f1']*100:.1f}".replace('.', ',')} → +40 puan)</div></div>
      <div class="kpi-box"><div class="kpi-val">40 / 40</div><div class="kpi-lbl">Uçtan Uca Test Başarısı<br>(Recall@4: %100,0)</div></div>
      <div class="kpi-box"><div class="kpi-val">16,2 ms</div><div class="kpi-lbl">Canlı Bulut Hafif Mod<br>(Streamlit Cloud)</div></div>
    </div>
  </div>
  <div class="cover-bottom">
    <div>Hazırlayan: <strong>Hasan Özel</strong> &nbsp;|&nbsp; GitHub: <strong>{GITHUB_URL}</strong></div>
    <div>Canlı Uygulama: <strong>Streamlit Community Cloud</strong> &nbsp;|&nbsp; 2026</div>
  </div>
</section>

<!-- ==================== SLAYT 2: PROBLEM VE AMAÇ ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="slide-kicker">01 · Giriş ve Motivasyon</div>
      <div class="slide-title">Problem Tanımı: Neden Bu Sisteme İhtiyaç Var?</div>
    </div>
    <div class="slide-chip">Sunum Süresi: ~1 dk</div>
  </div>
  <div class="slide-body">
    <div class="grid-2">
      <div class="card red">
        <h3>Mevcut Klinik & Kullanıcı Sorunları</h3>
        <ul>
          <li><strong>Okunması Zor Resmi Belgeler:</strong> TİTCK Kullanma Talimatları (KT) ortalama 6–10 sayfa, küçük punto ve yoğun tıbbi terminoloji içerir; hasta aradığı doz veya "aç/tok" bilgisini hızla bulamaz.</li>
          <li><strong>Çoklu İlaç (Polifarmasi) Riski:</strong> Kronik hastalarda 2–6 ilacın aynı anda kullanımı sırasında NSAİİ + kan sulandırıcı veya tansiyon ilacı çatışmaları gözden kaçabilmektedir.</li>
          <li><strong>Genel Amaçlı LLM Halüsinasyonu:</strong> ChatGPT vb. genel modeller Türkiye'ye özgü ticari markaları (Parol, Apranax, Arveles, Coraspin, Beloc) karıştırabilir, kaynak göstermeden uydurma doz üretebilir.</li>
          <li><strong>Resmi Güncellik Eksikliği:</strong> Genel modellerin eğitim kesim tarihleri geride kalır; Sağlık Bakanlığı TİTCK onaylı güncel prospektüse doğrudan bağlı değildir.</li>
        </ul>
      </div>
      <div class="card green">
        <h3>Geliştirdiğimiz Çözümün Temel Hedefleri</h3>
        <ul>
          <li><strong>%100 Resmi Kaynağa Dayalı Üretim (RAG):</strong> Tüm yanıtlar yalnızca TİTCK'nın resmi hasta dostu KT PDF'lerinden getirilen pasajlara dayanır; kaynak PDF bağlantısı doğrudan gösterilir.</li>
          <li><strong>Türkçe Marka, Muadil & Yazım Toleransı:</strong> 15.973 satırlık resmi katalog üzerinden muadil çözümleme (<em>Minoset → Parol</em>), tuz eşleştirme ve fonetik yazım hatası düzeltme (<em>Apranaks → Apranax</em>).</li>
          <li><strong>Klinik Güvenlik & Risk Sınıflandırma:</strong> BERTurk v2 + Acil Kırmızı Bayrak + Hasta Profili (hamilelik, emzirme, mide, böbrek/karaciğer) ile katmanlı koruma.</li>
          <li><strong>Çift Modlu Ücretsiz Canlı Dağıtım:</strong> Hem yerel RTX 4070 GPU ortamında hem de 1 GB RAM'li Streamlit Community Cloud üzerinde kesintisiz çalışma.</li>
        </ul>
      </div>
    </div>
    <div class="card blue">
      <h3>Sunum Yol Haritası (Bugün Neleri Anlatacağım?)</h3>
      <p>
        <strong>1.</strong> Literatür Taraması &amp; Kuramsal Temel &nbsp;→&nbsp;
        <strong>2.</strong> Kullanılan Teknolojiler &amp; Veri Seti (1.441 KT) &nbsp;→&nbsp;
        <strong>3.</strong> Mimari: 5 Aşamalı Tespit, 24 Sınıf Köprüsü, Hibrit RAG &nbsp;→&nbsp;
        <strong>4.</strong> BERTurk v2 Eğitimi (%59 → %99) &nbsp;→&nbsp;
        <strong>5.</strong> 40 Senaryoluk Değerlendirme &nbsp;→&nbsp;
        <strong>6.</strong> Canlı Arayüz &amp; Demo
      </p>
    </div>
  </div>
  {slide_footer(2, "Açılışta 'ChatGPT zaten var, neden bunu yaptın?' sorusunun cevabını baştan ver: Resmi TİTCK kaynağı, sıfır uydurma marka, 24 sınıf etkileşim matrisi ve kaynak PDF linki.")}
</section>

<!-- ==================== SLAYT 3: LİTERATÜR TARAMASI ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="slide-kicker">02 · Literatür Taraması ve Akademik Çerçeve</div>
      <div class="slide-title">Çalışmanın Dayandığı Bilimsel Temeller ve Literatürdeki Boşluk</div>
    </div>
    <div class="slide-chip">7 Temel Akademik Referans</div>
  </div>
  <div class="slide-body">
    <table>
      <thead>
        <tr>
          <th style="width:20%;">Çalışma / Kaynak</th>
          <th style="width:22%;">Yöntem / Kavram</th>
          <th style="width:58%;">Literatürdeki Katkısı ve Projemizdeki Kullanım Yeri</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Vaswani vd. (2017)</strong><br>NeurIPS</td>
          <td>Transformer Mimarisi</td>
          <td>Öz-dikkat (self-attention) mekanizması; projemizdeki hem gömme (embedding), hem BERTurk sınıflandırıcı hem de LLM katmanlarının temel mimarisi.</td>
        </tr>
        <tr>
          <td><strong>Lewis vd. (2020)</strong><br>NeurIPS</td>
          <td>RAG (Erişim Destekli Üretim)</td>
          <td>Dil modelini harici bilgi tabanından getirilen pasajlara koşullandırarak klinik halüsinasyonu azaltır; sistemimizde resmi TİTCK KT pasajları bağlam olarak verilir.</td>
        </tr>
        <tr>
          <td><strong>Reimers &amp; Gurevych (2019)</strong><br>EMNLP</td>
          <td>Sentence-BERT (Yoğun Vektör)</td>
          <td>Anlamsal cümle benzerliği için çok dilli <code>paraphrase-multilingual-MiniLM-L12-v2</code> (384 boyutlu) vektörleri ChromaDB üzerinde kullanıldı.</td>
        </tr>
        <tr>
          <td><strong>Robertson &amp; Zaragoza (2009)</strong></td>
          <td>BM25 (Sözcüksel Erişim)</td>
          <td>Yoğun vektörler <em>"greyfurt", "varfarin", "aç/tok"</em> gibi kesin tıbbi terimleri kaçırabilir; BM25 ile birleştirilen Hibrit RAG üst sıralamayı (MRR) yükseltti.</td>
        </tr>
        <tr>
          <td><strong>Schweter (2020)</strong><br>Zenodo</td>
          <td>BERTurk (Türkçe BERT)</td>
          <td>35 GB Türkçe derlemle eğitilmiş <code>dbmdz/bert-base-turkish-cased</code> modeli, 4 sınıflı klinik risk sınıflandırması için alan-özgü verilerle ince ayarlandı.</td>
        </tr>
        <tr>
          <td><strong>Hu vd. (2021)</strong><br>ICLR</td>
          <td>LoRA (Düşük Dereceli Uyarlama)</td>
          <td>Yerel GPU'da <code>Qwen2.5-3B-Instruct</code> modelinin düşük bellek maliyetiyle prospektüs diline uyarlanması (isteğe bağlı yerel LoRA motoru).</td>
        </tr>
        <tr>
          <td><strong>TİTCK (2026)</strong><br>Sağlık Bakanlığı</td>
          <td>Resmi KÜB / KT Standardı</td>
          <td>KÜB (hekim odaklı) yerine yalnızca 5 standart bölümlü hasta dostu KT (Kullanma Talimatı) belgeleri hedeflendi; toplam 15.973 satırlık güncel katalog işlendi.</td>
        </tr>
      </tbody>
    </table>
    <div class="grid-3">
      <div class="card amber">
        <h3>Literatürdeki Boşluk 1: İngilizce Odaklılık</h3>
        <p>Çoğu klinik RAG ve DDI çalışması FDA/DailyMed (İngilizce) kaynaklıdır. Türkçe sondan eklemeli yapı ve Türkiye yerel marka/muadil eşlemesi ihmal edilmiştir.</p>
      </div>
      <div class="card amber">
        <h3>Literatürdeki Boşluk 2: Marka ↔ Sınıf Kopukluğu</h3>
        <p>Prospektüsler etkileşimde "Beloc" yazmaz, "beta blokör" yazar. Saf RAG bu köprüyü kuramadığından farmakolojik sınıf katmanı şarttır.</p>
      </div>
      <div class="card green">
        <h3>Bizim Özgün Akademik Katkımız</h3>
        <p>Resmi TİTCK verisi + 24 sınıf köprüsü + Türkçe fonetik düzeltme + sızıntısız BERTurk v2 (%99 F1) + çift modlu bulut mimarisini tek çatıda birleştirir.</p>
      </div>
    </div>
  </div>
  {slide_footer(3, "Hocaya özellikle şunu vurgula: 'Literatürde saf RAG veya saf sınıflandırıcı var; biz Türkçe prospektüslerdeki marka–farmakolojik sınıf kopukluğunu Hibrit RAG + 24 sınıf köprüsü + BERTurk v2 ile çözdük.'")}
</section>

<!-- ==================== SLAYT 4: TEKNOLOJİ YIĞINI ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="slide-kicker">03 · Kullanılan Araçlar ve Teknoloji Yığını</div>
      <div class="slide-title">Projede Hangi Teknolojileri Neden Kullandık?</div>
    </div>
    <div class="slide-chip">Python 3.14 · RTX 4070 · Bulut</div>
  </div>
  <div class="slide-body">
    <div class="grid-4">
      <div class="card">
        <h3>1. Veri Toplama &amp; PDF</h3>
        <ul>
          <li><strong>TİTCK DataTables API:</strong> CSRF oturumuyla 15.973 satırlık resmi katalog çekimi.</li>
          <li><strong><code>requests</code> + Rate-Limit:</strong> Saygılı 2 sn bekleme, kaldığı yerden devam.</li>
          <li><strong><code>PyMuPDF (fitz)</code>:</strong> Hızlı PDF metin çıkarımı ve bozuk dosya doğrulaması.</li>
          <li><strong>Regex Ayrıştırıcı:</strong> 6 standart KT bölümü + Türkçe <code>ı/i</code> normalizasyonu.</li>
        </ul>
      </div>
      <div class="card">
        <h3>2. Arama &amp; Vektör Katmanı</h3>
        <ul>
          <li><strong><code>ChromaDB</code>:</strong> 42.974 parçalık kalıcı yerel vektör veritabanı.</li>
          <li><strong><code>Sentence-Transformers</code>:</strong> <code>paraphrase-multilingual-MiniLM-L12-v2</code>.</li>
          <li><strong>Özel BM25 Motoru:</strong> Türkçe kök/ek toleranslı sözcüksel skorlama.</li>
          <li><strong><code>gzip + JSON</code>:</strong> 27 MB → 6,78 MB sıkıştırılmış bulut veri paketi.</li>
        </ul>
      </div>
      <div class="card">
        <h3>3. Derin Öğrenme &amp; LLM</h3>
        <ul>
          <li><strong><code>PyTorch + CUDA</code>:</strong> NVIDIA RTX 4070 FP16 hızlandırmalı eğitim.</li>
          <li><strong><code>HuggingFace Transformers</code>:</strong> <code>BERTurk</code> ince ayar (v2).</li>
          <li><strong>Bulut LLM (REST):</strong> Google <strong>Gemini API</strong> &amp; <strong>Groq (Llama-3.3-70B)</strong>.</li>
          <li><strong>Yerel LLM:</strong> <strong>Ollama (Qwen2.5)</strong> + isteğe bağlı <strong>LoRA</strong> + Ham Prospektüs.</li>
        </ul>
      </div>
      <div class="card">
        <h3>4. Arayüz &amp; Dağıtım</h3>
        <ul>
          <li><strong><code>Streamlit</code>:</strong> Gemini esinli Koyu/Parlak mod, 4 görünüm, kalıcı geçmiş.</li>
          <li><strong>Modüler Ayrım:</strong> <code>clinical_nlp.py</code> (çekirdek) / <code>app.py</code> (arayüz).</li>
          <li><strong><code>Git &amp; GitHub</code>:</strong> Sürüm kontrolü, hafif/ağır bağımlılık ayrımı.</li>
          <li><strong>Streamlit Cloud:</strong> Sıfır maliyetli canlı web yayını (&lt;200 MB RAM).</li>
        </ul>
      </div>
    </div>
    <div class="card blue">
      <h3>Neden İki Ayrı Gereksinim Dosyası (<code>requirements.txt</code> vs <code>requirements-local.txt</code>)?</h3>
      <p>
        Streamlit Community Cloud ücretsiz katmanda <strong>1 GB RAM</strong> sınırı uygular; <code>torch</code> + <code>chromadb</code> + <code>transformers</code> tek başına ~1,8 GB bellek tüketir. Bu nedenle bulut dağıtımında yalnızca <code>streamlit</code> ve <code>requests</code> yüklenir (<strong>&lt;200 MB RAM</strong>); motor otomatik olarak <strong>Bulut Hafif Mod</strong>'a (bellek-içi BM25 + 24 sınıf köprüsü + kural tabanlı risk + Gemini/Groq API) geçer. Yerel GPU'da ise tam <code>ChromaDB + BERTurk v2</code> çalışır.
      </p>
    </div>
    <div class="card dark">
      <h3>Proje Klasör Mimarisi (Hoca Kodu Sorarsa)</h3>
      <p style="font-family:Consolas,monospace; font-size:11.5px; line-height:1.5;">
        app/clinical_nlp.py (Saf klinik RAG, tespit, sınıf köprüsü, risk) &nbsp;|&nbsp;
        app/app.py (Gemini tarzı Streamlit arayüzü + LLM istemcileri) &nbsp;|&nbsp;
        scripts/fetch_titck_kt.py (TİTCK toplayıcı) &nbsp;|&nbsp;
        scripts/ingest_titck.py (PDF ayrıştırıcı + ChromaDB) &nbsp;|&nbsp;
        scripts/train_berturk_v2.py (BERTurk v2 eğitimi) &nbsp;|&nbsp;
        scripts/evaluate_system.py (40 senaryoluk otomatik test)
      </p>
    </div>
  </div>
  {slide_footer(4, "Burada yazılım mühendisliği olgunluğunu göster: 'İş mantığını (clinical_nlp.py) arayüzden (app.py) ayırdık; böylece hem otomatik 40 test yazabildik hem de bulutta PyTorch olmadan çalıştırabildik.'")}
</section>

<!-- ==================== SLAYT 5: VERİ SETİ VE ÖN İŞLEME ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="slide-kicker">04 · Veri Mühendisliği ve Kalite İyileştirme</div>
      <div class="slide-title">TİTCK Veri Seti Oluşturma, Temizleme ve Bölüm Ayrıştırma</div>
    </div>
    <div class="slide-chip">15.973 Katalog → 1.441 Temiz KT</div>
  </div>
  <div class="slide-body">
    <div class="grid-2-right" style="flex:1; align-items:stretch;">
      <div style="display:flex; flex-direction:column; gap:9px;">
        <div class="card">
          <h3>Veri Toplama &amp; Etken Tekilleştirme</h3>
          <ul>
            <li>TİTCK <code>/getkubktviewdatatable</code> uç noktasından <strong>15.973 satırlık</strong> güncel katalog çekildi.</li>
            <li>Aynı etken maddenin gereksiz onlarca doz/jenerik tekrarını indirmemek için etken anahtarına göre tekilleştirildi; ayaktan tedavide yaygın <strong>1.441 temiz KT PDF</strong> seçildi.</li>
            <li>KÜB formatındaki 2 dosya (<em>Kovipir, Sibaris</em>) otomatik elendi; <strong>42.974 chunk</strong> indekslendi.</li>
          </ul>
        </div>
        <div class="card amber">
          <h3>Çözülen 2 Kritik Veri Kalitesi Hatası</h3>
          <ul>
            <li><strong>Türkçe Noktasız <code>ı</code> Hatası:</strong> Büyük harfli Latin adları (<code>LYRICA, AUGMENTIN, IBUPROFEN</code>) Türkçe küçültülürken <em>Lyrıca, Augmentın</em>'a bozuluyordu. <code>balık yağı, sarmaşığı, arıtılmış</code> gibi gerçek Türkçe sözcükleri koruyan düzelticiyle <strong>450 bozuk marka → 0</strong>!</li>
            <li><strong>Etkileşim Bölümü Ayrıştırma:</strong> İçindekiler (TOC) geri düşmesi ve PDF başlık varyasyonları düzeltilerek ayrı <code>ilac_etkilesimleri</code> oranı <strong>%95,4'e (1.375/1.441)</strong> çıkarıldı.</li>
          </ul>
        </div>
        <div class="metric-strip" style="grid-template-columns: repeat(2, 1fr);">
          <div class="m-card"><div class="m-val">%{str(dq['catalog_coverage_pct']).replace('.', ',')}</div><div class="m-lbl">15.973 Satırlık Katalog Kapsamı (10.879 satır)</div></div>
          <div class="m-card"><div class="m-val">6,78 MB</div><div class="m-lbl">Sıkıştırılmış Bulut Paketi (27 MB → %75 küçülme)</div></div>
        </div>
      </div>
      <div class="img-box">
        <img src="{imgs['veri']}" alt="Veri Seti Dağılımı">
        <div class="img-cap">Şekil 1. 1.441 KT içindeki en yaygın 12 farmakolojik sınıf ve 15.973 satırlık TİTCK katalog kapsamı.</div>
      </div>
    </div>
  </div>
  {slide_footer(5, "Noktasız 'ı' (LYRICA → Lyrıca) düzeltmesi ve KÜB elemesi gerçek veri mühendisliği hikâyesidir — hocalar ham verideki kirli sorunları fark edip çözmeni çok takdir eder.")}
</section>

<!-- ==================== SLAYT 6: SİSTEM MİMARİSİ ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="slide-kicker">05 · Sistem Tasarımı</div>
      <div class="slide-title">Uçtan Uca Hibrit RAG, Sınıf Köprüsü ve Klinik Risk Mimarisi</div>
    </div>
    <div class="slide-chip">8 Katmanlı Modüler Boru Hattı</div>
  </div>
  <div class="slide-body">
    <div class="img-box" style="flex:1; padding:8px;">
      <img src="{imgs['mimari']}" alt="Sistem Mimarisi" style="max-height:112mm;">
      <div class="img-cap">Şekil 2. Verinin TİTCK'dan kullanıcı ekranına kadar izlediği 8 aşamalı uçtan uca akış.</div>
    </div>
    <div class="grid-3">
      <div class="card">
        <h3>Çevrimdışı Hazırlık (Katman 1–3)</h3>
        <p>TİTCK PDF toplama → 6 bölüm ayrıştırma → ChromaDB yoğun vektör indeksi (42.974 chunk) + bulut için <code>prospektusler.json.gz</code>.</p>
      </div>
      <div class="card blue">
        <h3>Çevrimiçi Klinik Zekâ (Katman 4–6)</h3>
        <p>5 aşamalı ilaç tespiti → Hibrit RAG + 24 sınıf köprüsü → BERTurk v2 + Acil Kırmızı Bayrak risk sınıflandırması.</p>
      </div>
      <div class="card green">
        <h3>Yanıt &amp; Deneyim (Katman 7–8)</h3>
        <p>Sadece getirilen resmi pasajlara bağlı LLM yanıtı + tıklanabilir resmi PDF bağlantıları + Gemini tarzı 4 görünümlü arayüz.</p>
      </div>
    </div>
  </div>
  {slide_footer(6, "Bu şemayı soldan sağa parmağınla takip ederek anlat: 'Üst satır çevrimdışı veri hazırlığı, orta satır her soruda milisaniyeler içinde çalışan klinik NLP çekirdeği, alt satır ise LLM ve arayüz.'")}
</section>

<!-- ==================== SLAYT 7: 5 AŞAMALI İLAÇ TESPİT MOTORU ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="slide-kicker">06 · Türkçe Klinik NLP — İlaç Tespiti</div>
      <div class="slide-title">5 Aşamalı İlaç Tespit ve Türkçe Fonetik Yazım Toleransı</div>
    </div>
    <div class="slide-chip">Sondan Eklemeli Türkçe &amp; Muadil Çözümleme</div>
  </div>
  <div class="slide-body">
    <div class="step-row">
      <div class="step-card">
        <div class="step-num">Aşama 1</div>
        <div class="step-title">Doğrudan KT Marka</div>
        <p>Türkçe ek soyma (<em>Parol'u, Apranax'ın, Augmentinle</em> → kök) sonrası 1.441 KT veritabanında birebir marka eşleşmesi.</p>
      </div>
      <div class="step-card">
        <div class="step-num">Aşama 2</div>
        <div class="step-title">Etken Madde Eşleme</div>
        <p>Hasta ticari marka yerine etken madde yazarsa (<em>ibuprofen → Nurofen, naproksen → Apranax</em>) tek etkenli KT'ye yönlendirilir.</p>
      </div>
      <div class="step-card">
        <div class="step-num">Aşama 3</div>
        <div class="step-title">Katalog &amp; Tuz Kökü</div>
        <p>15.973 satırlık TİTCK kataloğunda birebir (<em>Minoset → Parol</em>) veya tuz/hidrat soyma (<em>Omizol [sodyum] → Prosek</em>, <strong>+194 satır</strong>).</p>
      </div>
      <div class="step-card">
        <div class="step-num">Aşama 4</div>
        <div class="step-title">Tarihi Marka Köprüsü</div>
        <p>Güncel ruhsat listesinde olmayan ancak hastaların hâlâ sorduğu isimler (<em>Coumadin → Warfmadin [varfarin]</em>) güvenli eşlenir.</p>
      </div>
      <div class="step-card">
        <div class="step-num">Aşama 5</div>
        <div class="step-title">Fonetik Bulanık Eşleme</div>
        <p>Türkçe okunuş kuralları (<code>c↔k, x↔ks, ph↔f, y↔i</code>) + yüksek eşik (<code>≥ 0,82</code>): <em>Apranaks → Apranax, Korsapin → Coraspin</em>.</p>
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <h3>Gerçek Örneklerle Çözümleme Tablosu</h3>
        <table>
          <thead><tr><th>Hasta Yazımı</th><th>Tespit Aşaması</th><th>Çözülen Resmi KT</th></tr></thead>
          <tbody>
            <tr><td><code>"Parol'u aç mı içeyim?"</code></td><td>Aşama 1 (Ek soyma)</td><td><strong>Parol</strong> (parasetamol)</td></tr>
            <tr><td><code>"Minoset günde kaç tane?"</code></td><td>Aşama 3 (Katalog muadil)</td><td><strong>Parol</strong> (aynı etken: parasetamol)</td></tr>
            <tr><td><code>"Omizol yan etkileri"</code></td><td>Aşama 3 (Tuz kökü)</td><td><strong>Prosek</strong> (omeprazol)</td></tr>
            <tr><td><code>"Coumadin + Apranax"</code></td><td>Aşama 4 (Tarihi marka)</td><td><strong>Warfmadin</strong> + <strong>Apranax</strong></td></tr>
            <tr><td><code>"Agumentin ve Korsapin"</code></td><td>Aşama 5 (Fonetik)</td><td><strong>Augmentin</strong> + <strong>Coraspin</strong></td></tr>
          </tbody>
        </table>
      </div>
      <div class="card red">
        <h3>Güvenlik Kalkanı: Yanlış Pozitif ve Uydurma İlaç Koruması</h3>
        <ul>
          <li><strong>Yüksek Benzerlik Eşiği (0,82):</strong> Kısa Türkçe kelimelerin (<em>ağrı, baş, ateş, kan, su, yemek</em>) rastgele bir ilaç adıyla eşleşmesini engellemek için kapsamlı Türkçe durak kelime (stop-word) filtresi uygulanır.</li>
          <li><strong>Uydurma İlaç Testi:</strong> Kullanıcı <em>"Xyzflorin 500 mg ne işe yarar?"</em> gibi veritabanında olmayan bir ilaç sorduğunda sistem halüsinasyon yapmaz; kaydın bulunmadığını açıkça bildirir.</li>
          <li><strong>Çok Turlu Bağlam İzolasyonu:</strong> Önceki sohbette <em>Parol</em> konuşulduktan sonra <em>"Aç mı tok mu?"</em> denirse bağlamdan Parol'u anlar; ancak uydurma bir ilaç sorulduğunda eski ilacı sızdırmaz!</li>
        </ul>
      </div>
    </div>
  </div>
  {slide_footer(7, "Hocaya şunu söyle: 'Hastalar prospektüsteki gibi kusursuz yazmaz; Agumentin, Apranaks, Minoset, Coumadin yazar. 5 aşamalı motor tüm bunları halüsinasyon olmadan doğru resmi KT'ye bağlar.'")}
</section>

<!-- ==================== SLAYT 8: SINIF KÖPRÜSÜ & HİBRİT RAG ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="slide-kicker">07 · Klinik Etkileşim Zekâsı ve Bilgi Erişimi</div>
      <div class="slide-title">24 Farmakolojik Sınıf Köprüsü ve Sorgu Niyeti Yönlendirmeli Hibrit RAG</div>
    </div>
    <div class="slide-chip">Vektör + BM25 + Bölüm Niyeti</div>
  </div>
  <div class="slide-body">
    <div class="grid-2">
      <div class="card">
        <h3>24 Farmakolojik Sınıf Köprüsü (509 İlaç Sınıflı)</h3>
        <p style="margin-bottom:6px;">
          Resmi KT belgeleri etkileşimlerde genellikle <strong>ticari marka yerine farmakolojik sınıf</strong> yazar. Örneğin <em>Apranax</em> KT'sinde <em>"Beloc"</em> geçmez, <em>"beta blokörlerin tansiyon düşürücü etkisini azaltabilir"</em> yazar.
        </p>
        <ul>
          <li><strong>Tanımlanan 24 Sınıf:</strong> NSAİİ, Antiagregan, Antikoagülan, Beta Blokör, ACE İnhibitörü, ARB, Kalsiyum Kanal Blokörü, Diüretik, SSRI/SNRI, Kortikosteroid, PPI, Statin, Kinolon, Makrolid, Opioid, Benzodiazepin, Antidiyabetik, Parasetamol vb.</li>
          <li><strong>Kritik Sınıf Çifti Kuralları:</strong>
            <br><span class="tag r">Yüksek Risk</span> NSAİİ + NSAİİ (<em>Apranax + Arveles</em> — çift doz/ülser riski)
            <br><span class="tag r">Yüksek Risk</span> NSAİİ + Antiagregan / Antikoagülan (<em>Apranax + Coraspin</em> — kanama)
            <br><span class="tag a">Dikkat</span> NSAİİ + Beta Blokör / ACEi (<em>Apranax + Beloc</em> — tansiyon kontrolü)
          </li>
          <li><strong>Çoklu Etkileşim Matrisi:</strong> Seçilen 2–6 ilacın tüm ikili çiftlerini hem sınıf kuralı hem resmi KT pasajıyla analiz eder.</li>
        </ul>
      </div>
      <div class="card blue">
        <h3>Hibrit RAG + Türkçe Klinik Sorgu Genişletme</h3>
        <p style="margin-bottom:6px;">
          Hastanın günlük dili ile resmi prospektüs başlıkları arasında sözcüksel uçurum vardır. Bunu 3 mekanizmayla aştık:
        </p>
        <ul>
          <li><strong>1. Sorgu Genişletme (<code>sorgu_genislet</code>):</strong>
            <br><code>"aç mı tok mu"</code> → <em>yiyecek ve içecek ile kullanılması, yemekle, yemekten önce/sonra</em>
            <br><code>"günde kaç tane"</code> → <em>uygun kullanım ve doz, uygulama sıklığı, maksimum günlük doz</em>
          </li>
          <li><strong>2. Soru Bölüm Niyeti (<code>soru_bolum_niyeti</code>):</strong>
            Soru niyetine göre hedef KT bölümüne (<code>kullanim_dozaj</code>, <code>yan_etkiler</code>, <code>ilac_etkilesimleri</code>, <code>dikkat_edilmesi_gerekenler</code>) öncelik bonusu verilir.
          </li>
          <li><strong>3. Hibrit Skorlama:</strong>
            <code>Skor = Vektör Benzerliği + BM25 Kelime Örtüşmesi + Bölüm/Sınıf Bonusu</code>
          </li>
        </ul>
        <div class="card green" style="margin-top:8px; padding:8px 10px;">
          <p><strong>Gerçek Çözülen Hata Örneği:</strong> Önceki sürümde <em>"Parol aç mı tok mu?"</em> sorusunda sadece dozaj pasajı dönüyordu. Sorgu genişletme + çift bölüm erişimi ile <em>"PAROL'un yiyecek ve içecek ile kullanılması"</em> pasajı <strong>1. sırada</strong> gelmeye başladı.</p>
        </div>
      </div>
    </div>
  </div>
  {slide_footer(8, "Buradaki 'Apranax + Beloc → Beta Blokör' ve 'Parol aç mı tok mu?' örnekleri somut, anlaşılır ve hocanın kafasında algoritmanın neden gerekli olduğunu anında oturtur.")}
</section>

<!-- ==================== SLAYT 9: BERTURK V2 EĞİTİMİ ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="slide-kicker">08 · Derin Öğrenme — Klinik Risk Sınıflandırma</div>
      <div class="slide-title">BERTurk v1 → v2: Veri Sızıntısız Eğitim ve %99,0 Macro-F1</div>
    </div>
    <div class="slide-chip">RTX 4070 FP16 · 4 Klinik Sınıf</div>
  </div>
  <div class="slide-body">
    <div class="grid-2-right" style="flex:1; align-items:stretch;">
      <div style="display:flex; flex-direction:column; gap:8px;">
        <div class="card">
          <h3>4 Klinik Risk Sınıfı</h3>
          <ul>
            <li><span class="tag">0</span> <strong>BILGI_KULLANIM:</strong> Ne işe yarar, doz, aç/tok kullanımı.</li>
            <li><span class="tag a">1</span> <strong>YAN_ETKI_GENEL:</strong> Baş dönmesi, bulantı, yaygın yan etkiler.</li>
            <li><span class="tag r">2</span> <strong>YUKSEK_RISK_ACIL:</strong> Alerjik şok, mide kanaması, gebelik riski.</li>
            <li><span class="tag g">3</span> <strong>ILAC_ETKILESIMI:</strong> İki ilacın birlikte kullanımı / çatışma.</li>
          </ul>
        </div>
        <div class="card blue">
          <h3>Neden v1 Başarısızdı, v2'yi Nasıl Eğittik?</h3>
          <ul>
            <li><strong>v1 Zayıflığı:</strong> Sadece 13 ilacın 1.301 prospektüs cümlesiyle eğitilmişti; hasta sorularında <strong>%48,3 F1</strong> aldı ve masum sorularda yanlış kırmızı alarm verdi.</li>
            <li><strong>İlaç Bazlı Sızıntısız Bölünme (Leak-Free):</strong> 1.441 KT, <em>ilaç seviyesinde</em> %80 eğitim / %10 doğrulama / %10 test olarak ayrıldı; testteki hiçbir ilaç eğitimde görülmedi!</li>
            <li><strong>Dengeli Veri + Hiperparametreler:</strong> 12.200 eğitim / 1.880 val / 1.880 test (prospektüs + hasta soruları), <code>dbmdz/bert-base-turkish-cased</code>, 3 epoch, batch=32, lr=2.5e-5, label smoothing=0.05, cosine schedule.</li>
          </ul>
        </div>
        <div class="card red" style="padding:8px 11px;">
          <p><strong>Hibrit Güvenlik Katmanı:</strong> BERTurk v2 çıktısı, <em>"yüz/boğaz şişmesi, nefes alamama, siyah dışkı"</em> gibi deterministik <strong>Acil Kırmızı Bayrak</strong> kurallarıyla desteklenir.</p>
        </div>
      </div>
      <div class="img-box">
        <img src="{imgs['bert_bar']}" alt="BERTurk v1 vs v2">
        <div class="img-cap">Şekil 3. Aynı görülmemiş 1.880 test örneğinde BERTurk v1 (%59,0) vs v2 (%99,0) karşılaştırması.</div>
      </div>
    </div>
  </div>
  {slide_footer(9, "Hoca 'test verisi eğitime sızmış mı?' diye mutlaka sorar — 'Hayır hocam, bölünmeyi cümle değil İLAÇ bazında yaptık; test setindeki ilaçları model eğitimde hiç görmedi' cevabını özellikle vurgula!")}
</section>

<!-- ==================== SLAYT 10: KARMAŞIKLIK MATRİSİ ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="slide-kicker">09 · Deneysel Sonuçlar — Sınıflandırıcı Analizi</div>
      <div class="slide-title">BERTurk v1 vs v2 Karmaşıklık Matrisleri ve Sınıf Bazlı Metrikler</div>
    </div>
    <div class="slide-chip">Görülmemiş Test Seti: N = 1.880</div>
  </div>
  <div class="slide-body">
    <div class="img-box" style="padding:6px;">
      <img src="{imgs['bert_cm']}" alt="Confusion Matrix" style="max-height:92mm;">
      <div class="img-cap">Şekil 4. BERTurk v1 (sol, yaygın sınıf karışıklığı) ve BERTurk v2 (sağ, neredeyse tam köşegen) karmaşıklık matrisleri.</div>
    </div>
    <table>
      <thead>
        <tr>
          <th>Değerlendirme Metriği (N = 1.880)</th>
          <th>BERTurk v1 (13 İlaç / 1.301 Örnek)</th>
          <th>BERTurk v2 (1.441 KT / 12.200 Örnek)</th>
          <th>Mutlak İyileşme</th>
        </tr>
      </thead>
      <tbody>
        <tr class="hl">
          <td>Genel Doğruluk (Accuracy) / Macro-F1</td>
          <td>%{f"{v1['accuracy']*100:.1f}".replace('.', ',')} / %{f"{v1['macro_f1']*100:.1f}".replace('.', ',')}</td>
          <td>%{f"{v2['accuracy']*100:.1f}".replace('.', ',')} / %{f"{v2['macro_f1']*100:.1f}".replace('.', ',')}</td>
          <td>+40,5 / +40,0 puan</td>
        </tr>
        <tr>
          <td>Prospektüs Alt Kümesi F1 (N = 1.400) &nbsp;|&nbsp; Hasta Sorusu F1 (N = 480)</td>
          <td>%{f"{v1['by_source_type']['prospektus']['macro_f1']*100:.1f}".replace('.', ',')} &nbsp;|&nbsp; %{f"{v1['by_source_type']['hasta_sorusu']['macro_f1']*100:.1f}".replace('.', ',')}</td>
          <td>%{f"{v2['by_source_type']['prospektus']['macro_f1']*100:.1f}".replace('.', ',')} &nbsp;|&nbsp; %{f"{v2['by_source_type']['hasta_sorusu']['macro_f1']*100:.1f}".replace('.', ',')}</td>
          <td>+36,9 puan &nbsp;|&nbsp; +51,7 puan</td>
        </tr>
        <tr>
          <td>Sınıf Bazlı F1 (Bilgi / Yan Etki / Yüksek Risk / Etkileşim)</td>
          <td>%51,5 / %69,7 / %54,8 / %60,2</td>
          <td><strong>%99,4 / %98,7 / %98,7 / %99,4</strong></td>
          <td>Tüm sınıflarda &gt; %98,7</td>
        </tr>
      </tbody>
    </table>
  </div>
  {slide_footer(10, "Sol matriste v1'in 149 yüksek risk cümlesini 'Bilgi' diye kaçırdığını (tehlikeli yanlış negatif!), sağ matriste ise v2'nin 470 yüksek risk örneğinin 466'sını doğru yakaladığını işaret et.")}
</section>

<!-- ==================== SLAYT 11: 40 SENARYOLUK DEĞERLENDİRME ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="slide-kicker">10 · Uçtan Uca Değerlendirme ve Bulut Performansı</div>
      <div class="slide-title">40 Senaryoluk Otomatik Test Paketi: Yerel GPU vs Bulut Hafif Mod</div>
    </div>
    <div class="slide-chip">scripts/evaluate_system.py</div>
  </div>
  <div class="slide-body">
    <div class="img-box" style="padding:6px;">
      <img src="{imgs['eval_bar']}" alt="Sistem Değerlendirme" style="max-height:84mm;">
      <div class="img-cap">Şekil 5. 8 kategoride 40 senaryonun başarı oranı (sol) ve Yerel GPU ile Bulut Hafif Mod karşılaştırması (sağ).</div>
    </div>
    <div class="grid-2">
      <table>
        <thead>
          <tr><th>Metrik</th><th>Yerel GPU (ChromaDB + BERTurk)</th><th>Bulut Hafif Mod (BM25 + Kural)</th></tr>
        </thead>
        <tbody>
          <tr class="hl"><td>Genel Test Başarısı (40 Senaryo)</td><td>40 / 40 (%100,0)</td><td>39 / 40 (%97,5)</td></tr>
          <tr><td>Bilgi Erişimi Recall@4 (33 Sorgu)</td><td>%100,0 (33/33)</td><td>%97,0 (32/33)</td></tr>
          <tr><td>Sıralama Kalitesi MRR@4</td><td>0,965</td><td>0,864</td></tr>
          <tr><td>Ortalama Sorgu Gecikmesi / RAM</td><td>{str(EVAL['summary']['avg_latency_ms']).replace('.', ',')} ms / ~1,8 GB</td><td><strong>16,2 ms / &lt;200 MB</strong></td></tr>
        </tbody>
      </table>
      <div class="card green">
        <h3>Test Edilen 8 Kritik Kategori (Örnekler)</h3>
        <ul>
          <li><strong>Tek İlaç &amp; Katalog/Tuz Eşdeğeri (12):</strong> Parol doz, Minoset, Omizol.</li>
          <li><strong>Yazım Hatası Toleransı (4):</strong> Apranaks, Agumentin, Korsapin, Ventolyn.</li>
          <li><strong>İkili &amp; Çoklu Etkileşim (11):</strong> Apranax+Coraspin, Apranax+Beloc, 3'lü matris.</li>
          <li><strong>Klinik Risk &amp; Yanlış Alarm Koruması (8):</strong> Parol gebelikte kırmızı alarm <em>vermez</em>, Apranax <em>verir</em>; yüz şişmesinde acil uyarı.</li>
          <li><strong>Güvenlik &amp; Bağlam İzolasyonu (5):</strong> Uydurma ilaç reddi, çok turlu takip.</li>
        </ul>
      </div>
    </div>
  </div>
  {slide_footer(11, "Yerel GPU ile Bulut Hafif Mod arasındaki bilinçli mühendislik ödünleşimini (trade-off) anlat: 'Sadece 2,5 puanlık skor farkıyla 9 kat daha az RAM ve 6,5 kat daha hızlı arama elde ettik.'")}
</section>

<!-- ==================== SLAYT 12: CANLI ARAYÜZ 1 ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="slide-kicker">11 · Kullanıcı Arayüzü — Sohbet ve Klinik Risk</div>
      <div class="slide-title">Gemini Esintili Sohbet Arayüzü ve Etkileşim Yanıt Ekranı</div>
    </div>
    <div class="slide-chip">Canlı Uygulama Ekran Görüntüleri</div>
  </div>
  <div class="slide-body">
    <div class="grid-2" style="flex:1; align-items:stretch;">
      <div class="img-box">
        <img src="{imgs['ekran1']}" alt="Ana Ekran">
        <div class="img-cap">Koyu Mod karşılama ekranı, sade sol menü, Hasta Profili ve hızlı örnek soru çipleri.</div>
      </div>
      <div class="img-box">
        <img src="{imgs['ekran2']}" alt="Sohbet Etkileşim">
        <div class="img-cap">"Apranax + Coraspin" yanıtı, klinik risk rozeti, TİTCK kaynakları ve akıllı takip çipleri.</div>
      </div>
    </div>
    <div class="grid-4">
      <div class="card"><p><strong>Hasta Profili:</strong> Hamilelik, emzirme, mide, böbrek/karaciğer ve kan sulandırıcı etiketleri yanıtı kişiselleştirir.</p></div>
      <div class="card"><p><strong>Doğrulanabilir Kaynak:</strong> Her yanıtın altında tıklanabilir resmi TİTCK KT PDF pasajları yer alır.</p></div>
      <div class="card"><p><strong>Akıllı Takip Çipleri:</strong> Konuşulan ilaca göre "Aç mı tok mu?", "Yan etkileri?" tek tıkla sorulur.</p></div>
      <div class="card"><p><strong>Etik Uyarı:</strong> Alt bilgide yanıtların tıbbi tanı yerine geçmediği sürekli hatırlatılır.</p></div>
    </div>
  </div>
  {slide_footer(12, "Sade arayüz tercihini anlat: 'Hastayı teknik terimlerle veya veri tabanı sayaçlarıyla boğmak yerine, alışık olduğu modern sohbet (Gemini) deneyimini sunduk.'")}
</section>

<!-- ==================== SLAYT 13: CANLI ARAYÜZ 2 ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="slide-kicker">12 · Kullanıcı Arayüzü — Etkileşim Matrisi ve Karşılaştırma</div>
      <div class="slide-title">Çoklu İlaç Etkileşim Kontrolü ve Yan Yana İlaç Karşılaştırma</div>
    </div>
    <div class="slide-chip">Polifarmasi &amp; Klinik Karar Desteği</div>
  </div>
  <div class="slide-body">
    <div class="grid-2" style="flex:1; align-items:stretch;">
      <div class="img-box">
        <img src="{imgs['ekran4']}" alt="Çoklu Etkileşim Matrisi">
        <div class="img-cap">3 ilaçlı matris (Apranax + Coraspin + Beloc Zok): 2 Yüksek Riskli Çift + 1 Dikkat Gerektiren Çift.</div>
      </div>
      <div class="img-box">
        <img src="{imgs['ekran3']}" alt="Yan Yana Karşılaştırma">
        <div class="img-cap">Apranax vs Arveles yan yana kıyaslama: otomatik çift NSAİİ yüksek risk uyarısı ve bölüm kartları.</div>
      </div>
    </div>
    <div class="grid-2">
      <div class="card amber"><p><strong>Çoklu Etkileşim Matrisi (2–6 İlaç):</strong> N adet ilaç için tüm <code>N×(N-1)/2</code> çifti anında tarar; her çift için farmakolojik sınıf kuralı ile resmi KT etkileşim kanıtlarını bir arada gösterir.</p></div>
      <div class="card blue"><p><strong>Yan Yana Karşılaştırma:</strong> İki ilacın etken maddesini, ne işe yaradığını, dozunu, gebelik/emzirme uyarılarını ve birlikte kullanım riskini tek ekranda karşılaştırır.</p></div>
    </div>
  </div>
  {slide_footer(13, "Sol ekrandaki Apranax + Coraspin + Beloc Zok örneği çok vurucu: 3 yaygın ilacı seçince 2 yüksek risk ve 1 tansiyon uyarısını resmi kanıtlarıyla anında çıkarıyor.")}
</section>

<!-- ==================== SLAYT 14: CANLI ARAYÜZ 3 ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="slide-kicker">13 · Kullanıcı Arayüzü — İlaç Rehberi &amp; Parlak Mod</div>
      <div class="slide-title">İlaç Rehberi, Muadil Listesi ve Koyu / Parlak Tema Desteği</div>
    </div>
    <div class="slide-chip">Parol İçin 73 Resmi TİTCK Muadili</div>
  </div>
  <div class="slide-body">
    <div class="grid-2-wide" style="flex:1; align-items:stretch;">
      <div class="img-box">
        <img src="{imgs['ekran5']}" alt="İlaç Rehberi Parlak Mod">
        <div class="img-cap">Parlak Mod görünümünde İlaç Rehberi: Parol için 73 birebir muadil marka ve resmi KT PDF bağlantıları.</div>
      </div>
      <div style="display:flex; flex-direction:column; gap:10px;">
        <div class="card">
          <h3>Muadil ve Kök Etken Keşfi</h3>
          <ul>
            <li>Seçilen ilacın etken maddesi ve farmakolojik sınıfı tek kartta özetlenir.</li>
            <li>15.973 satırlık TİTCK kataloğundan aynı etken maddeye sahip tüm muadiller (ör. Parol için <strong>73 marka</strong>: <em>Minoset, Calpol, Panadol, Tamol...</em>) tıklanabilir resmi PDF rozeti olarak listelenir.</li>
            <li>Farklı tuz/hidrat formları ayrı açılır panelde gösterilir.</li>
          </ul>
        </div>
        <div class="card blue">
          <h3>Akıcı Modüller Arası Geçiş</h3>
          <ul>
            <li><strong>Tek Tıkla Karşılaştırma:</strong> <em>"Bu ilacı başka bir ilaçla karşılaştır"</em> butonu seçili ilacı doğrudan karşılaştırma ekranına taşır.</li>
            <li><strong>Hızlı Katalog Araması:</strong> 15.973 markanın tamamında anlık arama ve karşılık gelen KT eşlemesini gösterme.</li>
            <li><strong>Tema Kalıcılığı:</strong> Koyu / Parlak mod tercihi oturumlar arası korunur.</li>
          </ul>
        </div>
      </div>
    </div>
  </div>
  {slide_footer(14, "Hastalar eczanede 'aynı etken maddeli muadili nedir?' diye sık sorar; bu ekranın TİTCK'nın 15.973 satırlık resmi verisinden canlı üretildiğini vurgula.")}
</section>

<!-- ==================== SLAYT 15: CANLI DEMO PLANI ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="slide-kicker">14 · Yarınki Canlı Demo Planı</div>
      <div class="slide-title">Hocanın Önünde 3 Dakikada Kusursuz Canlı Demo Akışı</div>
    </div>
    <div class="slide-chip">Adım Adım Uygulama Senaryosu</div>
  </div>
  <div class="slide-body">
    <div class="step-row">
      <div class="step-card">
        <div class="step-num">Adım 1 · 30 sn</div>
        <div class="step-title">Yazım Hatası + Doz</div>
        <p>Sohbete şunu yaz:<br><code>"Agumentin aç mı tok mu içilir?"</code><br><br><strong>Göster:</strong> Yazım hatasını <em>Augmentin</em>'e düzeltmesini, yemekle ilişkisini ve alttaki resmi TİTCK kaynağını aç.</p>
      </div>
      <div class="step-card">
        <div class="step-num">Adım 2 · 30 sn</div>
        <div class="step-title">Bağlam Takibi</div>
        <p>Hemen alttaki hazır çipe tıkla:<br><code>"Olası yan etkileri nelerdir?"</code><br><br><strong>Göster:</strong> İlaç adını tekrar yazmadan önceki sorudan <em>Augmentin</em>'i hatırladığını göster.</p>
      </div>
      <div class="step-card">
        <div class="step-num">Adım 3 · 40 sn</div>
        <div class="step-title">İkili Etkileşim</div>
        <p>Yeni sohbet aç ve tıkla:<br><code>"Apranax + Coraspin"</code><br><br><strong>Göster:</strong> Mide kanaması uyarısını, klinik risk rozetini ve her iki ilacın resmi etkileşim pasajlarını göster.</p>
      </div>
      <div class="step-card">
        <div class="step-num">Adım 4 · 40 sn</div>
        <div class="step-title">Çoklu Matris &amp; Kıyas</div>
        <p>Sol menüden <strong>Etkileşim Kontrolü</strong>'ne geç; <em>Apranax, Coraspin, Beloc Zok</em> seç. Sonra <strong>İlaç Karşılaştır</strong>'da <em>Apranax vs Arveles</em> tıkla (çift NSAİİ uyarısı).</p>
      </div>
      <div class="step-card">
        <div class="step-num">Adım 5 · 40 sn</div>
        <div class="step-title">Muadil &amp; Güvenlik</div>
        <p><strong>İlaç Rehberi</strong>'nde <em>Parol</em> seç (73 muadil + Parlak Mod geçişi). İsteğe bağlı bonus: Sohbette <code>"Xyzflorin ne işe yarar?"</code> yazıp halüsinasyon yapmadığını göster!</p>
      </div>
    </div>
    <div class="grid-2">
      <div class="card green">
        <h3>Sunumdan 15 Dakika Önce Kontrol Listesi</h3>
        <ul>
          <li>Streamlit Cloud canlı bağlantısını önceden aç (uyku modundaysa 20–30 sn içinde uyansın).</li>
          <li>Örnek bir test sorusu sorup Gemini API yanıt hızının normal olduğunu kontrol et.</li>
          <li>İnternet kesintisine karşı bu PDF'teki canlı ekran görüntüleri (Slayt 12–14) yedek olarak hazır!</li>
        </ul>
      </div>
      <div class="card amber">
        <h3>Demo Sırasında Dikkat Edilecek Altın Kurallar</h3>
        <ul>
          <li>Yanıt geldikten sonra mutlaka <strong>"Resmi TİTCK Prospektüs Kaynakları"</strong> kutusunu açıp gerçek PDF linkini göster.</li>
          <li>Sol menüden <strong>Hasta Profili → Hamilelik</strong> seçip <em>"Apranax içebilir miyim?"</em> sorarsan kişiselleştirilmiş yüksek risk uyarısı çok etkileyici olur.</li>
          <li>Soru sorulmazsa bile son cümlede tıbbi sorumluluk sınırını kendin belirt (profesyonellik puanı kazandırır).</li>
        </ul>
      </div>
    </div>
  </div>
  {slide_footer(15, "Bu sayfayı sunumda ekrana yansıtmana gerek yok; yarın sabah demo sırasını ezberlemek ve 3 dakikada tüm güçlü özellikleri göstermek için senin kişisel rehberin.")}
</section>

<!-- ==================== SLAYT 16: HOCADAN GELEBİLECEK SORULAR ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="slide-kicker">15 · Jüri ve Hoca Soru-Cevap Hazırlığı</div>
      <div class="slide-title">Hocadan Gelebilecek 8 Kritik Soru ve Hazır Teknik Cevaplar</div>
    </div>
    <div class="slide-chip">Savunma Kılavuzu</div>
  </div>
  <div class="slide-body">
    <div class="qa-grid">
      <div class="qa-card">
        <div class="qa-q">1. "ChatGPT veya Gemini'ye sormaktan ne farkı var?"</div>
        <div class="qa-a">Genel modeller Türkiye'deki yerel markaları ve güncel TİTCK onaylarını garanti etmez, kaynak göstermeden halüsinasyon üretebilir. Bizim sistemimiz <strong>yalnızca 1.441 resmi TİTCK KT PDF'ine</strong> bağlıdır, kaynak PDF linkini verir, 24 sınıf etkileşim matrisi ve 73'e kadar resmi muadil sunar.</div>
      </div>
      <div class="qa-card">
        <div class="qa-q">2. "BERTurk v2 neden %99 çıktı? Ezber (overfitting) mi var?"</div>
        <div class="qa-a">Veri sızıntısını önlemek için bölünmeyi cümle değil <strong>ilaç bazında (%80/%10/%10)</strong> yaptık; testteki 1.880 örneğin ilaçları eğitimde hiç görülmedi. Yüksek başarının nedeni, prospektüs bölümlerinin dilsel olarak belirgin olması ve hasta sorusu kalıplarının dengeli eklenmesidir; gerçek dünya klinik testleri gelecek çalışma olarak planlandı.</div>
      </div>
      <div class="qa-card">
        <div class="qa-q">3. "Neden sadece vektör araması değil de Hibrit RAG kullandın?"</div>
        <div class="qa-a">Yoğun vektörler anlamsal olarak iyidir ama <em>"aç/tok"</em>, <em>"greyfurt"</em>, <em>"varfarin"</em> gibi kesin tıbbi terimlerde bazen dozaj pasajını öne çıkarır. BM25 + sorgu genişletme + bölüm niyeti ekleyerek Recall@4'ü <strong>%100</strong>'e, MRR@4'ü <strong>0,965</strong>'e taşıdık.</div>
      </div>
      <div class="qa-card">
        <div class="qa-q">4. "Veritabanında olmayan bir ilaç sorulursa ne oluyor?"</div>
        <div class="qa-a">5 aşamalı tespit motoru 1.441 KT ve 15.973 katalog satırında eşleşme bulamazsa LLM'e rastgele bağlam göndermez; <strong>halüsinasyon yapmadan</strong> ilacın veritabanında bulunmadığını bildirir (40'lık testte 5/5 güvenlik başarısı).</div>
      </div>
      <div class="qa-card">
        <div class="qa-q">5. "Neden 15.973 ilacın hepsini değil de 1.441 PDF indirdin?"</div>
        <div class="qa-a">15.973 satırın büyük kısmı aynı etken maddenin farklı marka ve mg varyantlarıdır (ör. parasetamolden 73 marka). Etken madde bazlı tekilleştirme + tuz kökü eşlemesi ile sadece 1.441 PDF indirerek kataloğun <strong>%68,1'ini (10.879 satır)</strong> kapsadık.</div>
      </div>
      <div class="qa-card">
        <div class="qa-q">6. "Canlı sitede neden ChromaDB ve PyTorch kullanmadın?"</div>
        <div class="qa-a">Streamlit Community Cloud ücretsiz planda <strong>1 GB RAM</strong> sınırı koyar. Çift modlu mimari tasarladık: yerel GPU'da ChromaDB + BERTurk v2 (40/40), bulutta ise 6,78 MB sıkıştırılmış veriyle BM25 + sınıf köprüsü çalışır (&lt;200 MB RAM, 16,2 ms, 39/40).</div>
      </div>
      <div class="qa-card">
        <div class="qa-q">7. "LLM yanlış veya tehlikeli bir tıbbi tavsiye verirse ne olur?"</div>
        <div class="qa-a">Sistem tanı koymaz, yalnızca resmi KT metnini özetler. Üstüne 3 güvenlik katmanı ekledik: (1) Sadece getirilen pasajlara bağlı sistem istemi, (2) BERTurk v2 + Acil Kırmızı Bayrak kuralı, (3) Her yanıtta resmi PDF kaynağı ve hekim/eczacı uyarısı.</div>
      </div>
      <div class="qa-card">
        <div class="qa-q">8. "Eğittiğin LoRA modeli nerede kullanılıyor?"</div>
        <div class="qa-a">Yerel GPU ortamında <code>Qwen2.5-3B-Instruct</code> üzerine LoRA ince ayarı da desteklenmektedir. Bulutta ise sıfır sunucu maliyeti ve yüksek hız için Gemini API / Groq (Llama-3.3-70B) seçilebilir hâle getirilmiştir.</div>
      </div>
    </div>
  </div>
  {slide_footer(16, "Özellikle 1, 2, 3 ve 6. sorular bitirme jürilerinin favori sorularıdır — bu cevapları akşam bir kez sesli tekrar etmen yarın çok rahat etmeni sağlar.")}
</section>

<!-- ==================== SLAYT 17: KISITLAR, GELECEK VE KAYNAKÇA ==================== -->
<section class="slide">
  <div class="slide-header">
    <div>
      <div class="slide-kicker">16 · Kapanış, Kısıtlar ve Kaynakça</div>
      <div class="slide-title">Kısıtlar, Gelecek Çalışmalar, Kaynakça ve Proje Erişimi</div>
    </div>
    <div class="slide-chip">Teşekkürler &amp; Sorular</div>
  </div>
  <div class="slide-body">
    <div class="grid-2">
      <div class="card amber">
        <h3>Bilinen Kısıtlar (Dürüst Mühendislik Değerlendirmesi)</h3>
        <ul>
          <li><strong>Kapsam Sınırı:</strong> Ayaktan tedavideki 1.441 etken grubu (katalogda %68,1) kapsanmıştır; hastane içi kemoterapi, aşı ve nadir parenteral ürünler kapsam dışındadır.</li>
          <li><strong>Eski Taranmış PDF'ler:</strong> 1.441 belgenin %4,6'sında (66 PDF) eski OCR kalitesi nedeniyle ayrı etkileşim alt başlığı ayrıştırılamamış, tüm metin üzerinden arama yapılmıştır.</li>
          <li><strong>Klinik Onay:</strong> Üretilen yanıtlar bilgi erişimini kolaylaştırır; hekim/eczacı klinik değerlendirmesinin yerine geçmez.</li>
        </ul>
      </div>
      <div class="card green">
        <h3>Gelecek Çalışmalar</h3>
        <ul>
          <li><strong>İlaç Kutusu / Reçete OCR:</strong> Kullanıcının kutu fotoğrafını çekerek ilaçları otomatik çoklu etkileşim matrisine eklemesi.</li>
          <li><strong>Uzman Klinik Değerlendirme:</strong> Eczacı ve hekim paneliyle LLM yanıtlarının Likert ölçeğinde klinik doğruluk değerlendirmesi.</li>
          <li><strong>Otomatik TİTCK Senkronizasyonu:</strong> GitHub Actions ile yeni onaylanan KT belgelerinin haftalık otomatik güncellenmesi.</li>
          <li><strong>NLI Sadakat Denetimi:</strong> LLM çıktısındaki her cümlenin getirilen KT kaynağıyla otomatik doğruluk kontrolü.</li>
        </ul>
      </div>
    </div>
    <div class="card">
      <h3>Seçilmiş Kaynakça (APA)</h3>
      <p style="font-size:10.6px; line-height:1.42;">
        • Hu, E. J. vd. (2021). <em>LoRA: Low-Rank Adaptation of Large Language Models.</em> ICLR. &nbsp;
        • Lewis, P. vd. (2020). <em>Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.</em> NeurIPS, 33, 9459–9474. &nbsp;
        • Reimers, N., &amp; Gurevych, I. (2019). <em>Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.</em> EMNLP. &nbsp;
        • Robertson, S., &amp; Zaragoza, H. (2009). <em>The Probabilistic Relevance Framework: BM25 and Beyond.</em> Foundations and Trends in IR, 3(4). &nbsp;
        • Schweter, S. (2020). <em>BERTurk — BERT models for Turkish.</em> Zenodo. &nbsp;
        • TİTCK (2026). <em>Resmi KÜB/KT Veritabanı.</em> T.C. Sağlık Bakanlığı (titck.gov.tr/kubkt). &nbsp;
        • Vaswani, A. vd. (2017). <em>Attention Is All You Need.</em> NeurIPS, 30.
      </p>
    </div>
    <div class="card dark" style="display:flex; justify-content:space-between; align-items:center; padding:10px 16px;">
      <div>
        <strong style="color:#ffffff; font-size:14px;">Açık Kaynak Proje Deposu:</strong>
        <span style="color:#93c5fd; font-size:14px; font-family:Consolas,monospace; margin-left:8px;">{GITHUB_URL}</span>
      </div>
      <div style="color:#cbd5e1; font-size:13px;">Dinlediğiniz için teşekkür ederim — Sorularınızı alabilirim.</div>
    </div>
  </div>
  {slide_footer(17, "Kısıtları kendin açıkça söylemen jüride güven oluşturur; kapanışta GitHub linkini ekranda bırakıp canlı demoya veya soru-cevaba geçebilirsin.")}
</section>

</body>
</html>
"""
    return html


def main() -> None:
    html = build_html()
    HTML_OUT.write_text(html, encoding="utf-8")

    tmp_profile = BASE_DIR / ".tmp_chrome_pdf_profile"
    tmp_profile.mkdir(parents=True, exist_ok=True)
    try:
        file_url = HTML_OUT.resolve().as_uri()
        cmd = [
            CHROME_PATH,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            f"--user-data-dir={tmp_profile}",
            f"--print-to-pdf={PDF_OUT}",
            "--print-to-pdf-no-header",
            file_url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode != 0 or not PDF_OUT.exists():
            raise RuntimeError(f"Chrome PDF üretimi başarısız (kod {res.returncode}): {res.stderr}")
        print(f"PDF üretildi: {PDF_OUT} ({PDF_OUT.stat().st_size / (1024*1024):.2f} MB)")
    finally:
        shutil.rmtree(tmp_profile, ignore_errors=True)
        if HTML_OUT.exists():
            HTML_OUT.unlink()


if __name__ == "__main__":
    main()
