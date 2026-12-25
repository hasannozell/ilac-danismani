"""Bitirme tezi için 300 DPI yayın kalitesinde 5 bilimsel şekil/grafik üretir.

Çıktılar: rapor/gorseller/sekil_01..05_*.png
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.clinical_nlp import FARMAKOLOJIK_SINIFLAR, _prospektus_json_oku, farmakolojik_siniflar_bul

OUT_DIR = BASE_DIR / "rapor" / "gorseller"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

BERT_METRICS = json.loads((BASE_DIR / "data" / "berturk_eval_metrics.json").read_text(encoding="utf-8"))
EVAL_REPORT = json.loads((BASE_DIR / "data" / "eval_report.json").read_text(encoding="utf-8"))


def sekil_01_mimari():
    fig, ax = plt.subplots(figsize=(12, 6.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    ax.text(
        6.0, 6.15,
        "İlaç Prospektüs Danışmanı — Uçtan Uca Hibrit RAG ve Klinik Risk Analizi Mimarisi",
        ha="center", va="center", fontsize=13, fontweight="bold", color="#0f172a",
    )

    def kutu(x, y, w, h, baslik, alt, renk, kenar):
        box = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor=renk, edgecolor=kenar, linewidth=1.6,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.65, baslik, ha="center", va="center", fontsize=9.6, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, y + h * 0.28, alt, ha="center", va="center", fontsize=8.0, color="#334155")

    def ok(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.65,head_width=0.35", color="#475569", lw=1.6),
        )

    # Katman 1: Veri Toplama ve İşleme
    kutu(0.3, 4.35, 3.2, 1.25, "1. Veri Toplama (TİTCK)", "Resmi DataTables API\n15.973 katalog satırı • 1.441 KT PDF", "#eff6ff", "#2563eb")
    kutu(4.4, 4.35, 3.2, 1.25, "2. Ayrıştırma & Temizleme", "PyMuPDF + 6 KT Bölümü (%95,4 etkileşim)\nTürkçe yazım & tuz normalizasyonu", "#f0fdf4", "#16a34a")
    kutu(8.5, 4.35, 3.2, 1.25, "3. İndeksleme & Bilgi Katmanı", "ChromaDB (42.974 parça • MiniLM-L12)\nBulut Hafif Mod (6,78 MB .json.gz)", "#fefce8", "#ca8a04")

    # Katman 2: Klinik NLP Çekirdeği
    kutu(0.3, 2.25, 3.5, 1.35, "4. İlaç Tespit Motoru", "Marka → Etken → Katalog Eşdeğer\nTuz Kökü + Fonetik Yazım Toleransı", "#f5f3ff", "#7c3aed")
    kutu(4.25, 2.25, 3.5, 1.35, "5. Hibrit RAG & Sınıf Köprüsü", "Vektör + BM25 + Bölüm Niyeti\n24 Farmakolojik Sınıf • Çoklu Matris", "#ecfeff", "#0891b2")
    kutu(8.2, 2.25, 3.5, 1.35, "6. Klinik Risk Sınıflandırıcı", "BERTurk v2 (Macro-F1: %99,0)\n+ Acil Kırmızı Bayrak & Gebelik Kuralı", "#fef2f2", "#dc2626")

    # Katman 3: Üretim ve Arayüz
    kutu(1.6, 0.35, 4.0, 1.2, "7. Doğal Dil Yanıt Motoru (LLM)", "Bulut: Gemini API / Groq (Llama-3.3-70B)\nYerel: Ollama (Qwen2.5) / Fine-Tuned LoRA", "#f8fafc", "#334155")
    kutu(6.4, 0.35, 4.0, 1.2, "8. Gemini Tarzı Streamlit Arayüzü", "Sohbet • Çoklu Etkileşim • İlaç Rehberi\nYan Yana Karşılaştırma • Koyu/Parlak Mod", "#eff6ff", "#1d4ed8")

    # Oklar
    ok(3.62, 4.97, 4.28, 4.97)
    ok(7.72, 4.97, 8.38, 4.97)
    ok(10.1, 4.23, 6.0, 3.72)
    ok(3.92, 2.92, 4.13, 2.92)
    ok(7.87, 2.92, 8.08, 2.92)
    ok(6.0, 2.13, 3.6, 1.67)
    ok(9.95, 2.13, 8.4, 1.67)
    ok(5.72, 0.95, 6.28, 0.95)

    fig.savefig(OUT_DIR / "sekil_01_sistem_mimarisi.png")
    plt.close(fig)


def sekil_02_veri_seti():
    kayitlar = _prospektus_json_oku()
    sinif_sayac = Counter()
    for d in kayitlar:
        for s in farmakolojik_siniflar_bul(d.get("etken_madde", "")):
            sinif_sayac[FARMAKOLOJIK_SINIFLAR[s]["ad"].split("(")[0].strip()] += 1

    top12 = sinif_sayac.most_common(12)
    adlar = [x[0] for x in reversed(top12)]
    degerler = [x[1] for x in reversed(top12)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    renkler = sns.color_palette("Blues_d", len(adlar))
    bars = ax1.barh(adlar, degerler, color=renkler, edgecolor="#1e3a8a", linewidth=0.5)
    for b, val in zip(bars, degerler):
        ax1.text(val + 1.0, b.get_y() + b.get_height() / 2, str(val), va="center", fontsize=8.8, fontweight="bold", color="#1e293b")
    ax1.set_title("1.441 KT İçindeki En Yaygın 12 Farmakolojik Sınıf", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("Benzersiz Etken Grubu Sayısı", fontsize=9.5)
    ax1.set_xlim(0, max(degerler) * 1.18)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    dq = EVAL_REPORT["data_quality"]
    birebir = dq["catalog_exact_matched"]
    tuz = dq["catalog_salt_matched"]
    kalan = dq["catalog_rows"] - birebir - tuz
    pie_vals = [birebir, tuz, kalan]
    pie_labels = [
        f"Birebir Etken Eşleşmesi\n({birebir:,} satır • %{birebir*100/dq['catalog_rows']:.1f})",
        f"Tuz/Hidrat Eşleşmesi\n(+{tuz:,} satır • %{tuz*100/dq['catalog_rows']:.1f})",
        f"Hastane/Özel/Diğer\n({kalan:,} satır • %{kalan*100/dq['catalog_rows']:.1f})",
    ]
    wedges, _ = ax2.pie(
        pie_vals,
        labels=None,
        startangle=140,
        colors=["#2563eb", "#06b6d4", "#e2e8f0"],
        wedgeprops=dict(width=0.42, edgecolor="white", linewidth=2),
    )
    ax2.text(0, 0.06, f"%{dq['catalog_coverage_pct']}", ha="center", va="center", fontsize=18, fontweight="bold", color="#0f172a")
    ax2.text(0, -0.16, "Toplam Kapsam\n(10.879 / 15.973)", ha="center", va="center", fontsize=8.5, color="#475569")
    ax2.set_title("TİTCK 15.973 Satırlık Katalog Kapsamı", fontsize=11, fontweight="bold", pad=10)
    ax2.legend(wedges, pie_labels, loc="lower center", bbox_to_anchor=(0.5, -0.22), frameon=False, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "sekil_02_veri_seti_dagilimi.png")
    plt.close(fig)


def sekil_03_berturk_karsilastirma():
    v1 = BERT_METRICS["v1_test"]
    v2 = BERT_METRICS["v2_test"]

    metrikler = ["Genel Doğruluk", "Macro-F1", "Prospektüs F1", "Hasta Sorusu F1"]
    v1_skor = [
        v1["accuracy"] * 100,
        v1["macro_f1"] * 100,
        v1["by_source_type"]["prospektus"]["macro_f1"] * 100,
        v1["by_source_type"]["hasta_sorusu"]["macro_f1"] * 100,
    ]
    v2_skor = [
        v2["accuracy"] * 100,
        v2["macro_f1"] * 100,
        v2["by_source_type"]["prospektus"]["macro_f1"] * 100,
        v2["by_source_type"]["hasta_sorusu"]["macro_f1"] * 100,
    ]

    x = np.arange(len(metrikler))
    w = 0.34
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    b1 = ax.bar(x - w / 2, v1_skor, w, label="BERTurk v1 (13 İlaç / 1.301 Cümle)", color="#94a3b8", edgecolor="#475569")
    b2 = ax.bar(x + w / 2, v2_skor, w, label="BERTurk v2 (1.441 KT + Hasta Soruları / 12.200 Örnek)", color="#2563eb", edgecolor="#1e3a8a")

    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"%{h:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0f172a")

    ax.set_ylabel("Başarı Oranı (%)", fontsize=10)
    ax.set_title("BERTurk v1 vs v2 Klinik Risk Sınıflandırıcı Performansı (Görülmemiş 1.880 Test Örneği)", fontsize=11.2, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(metrikler, fontsize=9.8)
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "sekil_03_berturk_v1_vs_v2.png")
    plt.close(fig)


def sekil_04_confusion_matrix():
    kisa_etiket = ["Bilgi /\nKullanım", "Genel\nYan Etki", "Yüksek Risk\n/ Acil", "İlaç\nEtkileşimi"]
    cm_v1 = np.array(BERT_METRICS["v1_test"]["confusion_matrix"])
    cm_v2 = np.array(BERT_METRICS["v2_test"]["confusion_matrix"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.0))
    sns.heatmap(cm_v1, annot=True, fmt="d", cmap="OrRd", cbar=False, xticklabels=kisa_etiket, yticklabels=kisa_etiket, ax=ax1, annot_kws={"size": 10, "weight": "bold"})
    ax1.set_title("BERTurk v1 Karmaşıklık Matrisi (Macro-F1: %59,0)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.set_xlabel("Tahmin Edilen Sınıf", fontsize=9.5)
    ax1.set_ylabel("Gerçek Sınıf", fontsize=9.5)

    sns.heatmap(cm_v2, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=kisa_etiket, yticklabels=kisa_etiket, ax=ax2, annot_kws={"size": 10, "weight": "bold"})
    ax2.set_title("BERTurk v2 Karmaşıklık Matrisi (Macro-F1: %99,0)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.set_xlabel("Tahmin Edilen Sınıf", fontsize=9.5)
    ax2.set_ylabel("Gerçek Sınıf", fontsize=9.5)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "sekil_04_berturk_confusion_matrix.png")
    plt.close(fig)


def sekil_05_degerlendirme():
    all_res = EVAL_REPORT["chat_results"] + EVAL_REPORT["matrix_results"]
    cat_names = {
        "tek_ilac": "Tek İlaç (6)",
        "esdeger_katalog": "Katalog Eşdeğer (3)",
        "tuz_esdegeri": "Tuz Eşdeğeri (3)",
        "yazim_hatasi": "Yazım Hatası (4)",
        "ikili_etkilesim": "İkili Etkileşim (8)",
        "klinik_risk": "Klinik Risk & Profil (8)",
        "guvenlik_baglam": "Güvenlik & Bağlam (5)",
        "coklu_matris": "Çoklu Matris (3)",
    }
    cats, pcts = [], []
    for key, label in cat_names.items():
        items = [r for r in all_res if r["category"] == key]
        p = sum(1 for x in items if x["passed"]) * 100.0 / max(1, len(items))
        cats.append(label)
        pcts.append(p)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.9), gridspec_kw={"width_ratios": [1.35, 1.0]})

    bars = ax1.barh(list(reversed(cats)), list(reversed(pcts)), color="#16a34a", edgecolor="#14532d", alpha=0.88)
    for b, val in zip(bars, reversed(pcts)):
        ax1.text(val + 1.2, b.get_y() + b.get_height() / 2, f"%{val:.0f}", va="center", fontsize=9, fontweight="bold", color="#0f172a")
    ax1.set_xlim(0, 115)
    ax1.set_xlabel("Kategori Başarı Oranı (%)", fontsize=9.5)
    ax1.set_title("40 Senaryoluk Uçtan Uca Değerlendirme (GPU Tam Mod: 40/40)", fontsize=10.6, fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Sağ panel: Yerel GPU Mod vs Bulut Hafif Mod
    mod_metrik = ["Genel Skor\n(%)", "Recall@4\n(%)", "MRR@4\n(×100)"]
    gpu_vals = [100.0, EVAL_REPORT["ir_metrics"]["recall_at_4"] * 100, EVAL_REPORT["ir_metrics"]["mrr_at_4"] * 100]
    cloud_vals = [97.5, 97.0, 86.4]

    x = np.arange(len(mod_metrik))
    w = 0.34
    b1 = ax2.bar(x - w / 2, gpu_vals, w, label="Yerel GPU (ChromaDB + BERTurk v2)", color="#2563eb")
    b2 = ax2.bar(x + w / 2, cloud_vals, w, label="Bulut Hafif Mod (BM25 • 16 ms)", color="#0ea5e9")
    for bars_g in (b1, b2):
        for b in bars_g:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.3, f"{h:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(mod_metrik, fontsize=9.5)
    ax2.set_ylim(0, 118)
    ax2.set_title("Yerel GPU vs Bulut Hafif Mod Karşılaştırması", fontsize=10.6, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=8.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "sekil_05_sistem_degerlendirme.png")
    plt.close(fig)


def main():
    sekil_01_mimari()
    sekil_02_veri_seti()
    sekil_03_berturk_karsilastirma()
    sekil_04_confusion_matrix()
    sekil_05_degerlendirme()
    print("5 bilimsel şekil üretildi:")
    for p in sorted(OUT_DIR.glob("sekil_*.png")):
        print(f"  - {p.name} ({p.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
