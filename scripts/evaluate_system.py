"""İlaç Prospektüs Danışmanı kapsamlı otomatik değerlendirme betiği (40 senaryo + IR metrikleri).

Ölçülenler:
1. Veri & Sistem Sağlığı (kapsam, noktasız 'ı', etkileşim bölümü oranı, başlatma süresi)
2. BERTurk v1 vs v2 Macro-F1 / Accuracy karşılaştırması (data/berturk_eval_metrics.json)
3. 40 gerçekçi hasta senaryosu (tek ilaç, eşdeğer, tuz eşdeğeri, yazım hatası, sınıf köprülü
   ikili etkileşim, çoklu etkileşim matrisi, klinik risk & yanlış alarm koruması, bağlam güvenliği)
4. Bilgi Erişim (IR) Metrikleri: Recall@4 ve MRR@4
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

t0 = time.perf_counter()
from app.clinical_nlp import (  # noqa: E402
    CATALOG_PATH,
    ClinicalRAGEngine,
    etken_key_olustur,
    etken_temizle,
    gorunum_ad,
    ilac_yazi_duzelt,
    kok_etken_key_olustur,
    norm_key,
)

engine = ClinicalRAGEngine()
LOAD_SECONDS = time.perf_counter() - t0


@dataclass
class EvalCase:
    id: str
    category: str
    query: str
    prev_drugs: list[str]
    expect_detected_keywords: list[str]
    expect_missing_keywords: list[str]
    patient_profile: list[str] | None = None
    expect_equivalent: bool = False
    expect_salt_match: bool = False
    expect_typo_fix: bool = False
    expect_sections_any: tuple[str, ...] = ()
    expect_risks_any: tuple[str, ...] = ()
    forbid_risks: tuple[str, ...] = ()
    expect_reset_context: bool | None = None
    forbid_detected_keywords: list[str] | None = None


CASES: list[EvalCase] = [
    # --- A. Tek İlaç + Bölüm Niyeti Yönlendirmesi (6) ---
    EvalCase("A1", "tek_ilac", "Parol günde en fazla kaç tane içilir?", [], ["parol"], [], expect_sections_any=("nasil_kullanilir",), forbid_risks=("YUKSEK_RISK_ACIL",)),
    EvalCase("A2", "tek_ilac", "Augmentin aç mı tok mu içilir?", [], ["augmentin"], [], expect_sections_any=("nasil_kullanilir",), forbid_risks=("YUKSEK_RISK_ACIL",)),
    EvalCase("A3", "tek_ilac", "Lansor'un en sık yan etkileri nelerdir?", [], ["lansor"], [], expect_sections_any=("olasi_yan_etkiler",), forbid_risks=("YUKSEK_RISK_ACIL",)),
    EvalCase("A4", "tek_ilac", "Ventolin nasıl saklanmalıdır?", [], ["ventolin"], [], expect_sections_any=("saklanmasi",), forbid_risks=("YUKSEK_RISK_ACIL",)),
    EvalCase("A5", "tek_ilac", "Arveles diş ağrısına iyi gelir mi?", [], ["arveles"], [], expect_sections_any=("nedir_ne_icin_kullanilir",), forbid_risks=("YUKSEK_RISK_ACIL",)),
    EvalCase("A6", "tek_ilac", "Lyrica ne için kullanılır?", [], ["lyrica"], [], expect_sections_any=("nedir_ne_icin_kullanilir",), forbid_risks=("YUKSEK_RISK_ACIL",)),
    # --- B. Etken Madde & Eşdeğer Marka (Birebir + Tuz) (6) ---
    EvalCase("B1", "esdeger_katalog", "Minoset günde kaç kez alınır?", [], ["parol"], [], expect_equivalent=True, expect_sections_any=("nasil_kullanilir",)),
    EvalCase("B2", "esdeger_katalog", "İbuprofen mideye dokunur mu?", [], ["nurofen", "ibuprofen", "dolven", "advil", "brufen"], [], expect_sections_any=("dikkat_edilmesi_gerekenler", "olasi_yan_etkiler")),
    EvalCase("B3", "tuz_esdegeri", "Omizol aç karnına mı içilir?", [], ["prosek", "omeprol", "omeprazol"], [], expect_equivalent=True, expect_salt_match=True, expect_sections_any=("nasil_kullanilir",)),
    EvalCase("B4", "tuz_esdegeri", "Deksamet yan etkileri nelerdir?", [], ["dekort", "deksametazon"], [], expect_equivalent=True, expect_salt_match=True, expect_sections_any=("olasi_yan_etkiler",)),
    EvalCase("B5", "tuz_esdegeri", "Fosit idrar yolu enfeksiyonunda nasıl kullanılır?", [], ["monurol", "fosfomisin"], [], expect_equivalent=True, expect_salt_match=True, expect_sections_any=("nasil_kullanilir", "nedir_ne_icin_kullanilir"), forbid_risks=("YUKSEK_RISK_ACIL",)),
    EvalCase("B6", "esdeger_katalog", "Glifor nasıl kullanılır?", [], ["glucophage", "glifor", "matofin"], [], expect_sections_any=("nasil_kullanilir",)),
    # --- C. Yazım Hatası Toleransı (Fuzzy Matching) (4) ---
    EvalCase("F1", "yazim_hatasi", "Apranaks aç karnına içilir mi?", [], ["apranax"], [], expect_typo_fix=True, expect_sections_any=("nasil_kullanilir", "dikkat_edilmesi_gerekenler")),
    EvalCase("F2", "yazim_hatasi", "Agumentin yan etkileri neler?", [], ["augmentin"], [], expect_typo_fix=True, expect_sections_any=("olasi_yan_etkiler",)),
    EvalCase("F3", "yazim_hatasi", "Korsapin günde kaç tane alınır?", [], ["coraspin"], [], expect_typo_fix=True, expect_sections_any=("nasil_kullanilir",)),
    EvalCase("F4", "yazim_hatasi", "Ventolyn nasıl saklanır?", [], ["ventolin"], [], expect_typo_fix=True, expect_sections_any=("saklanmasi",)),
    # --- D. İkili İlaç + Farmakolojik Sınıf Köprülü Etkileşimler (8) ---
    EvalCase("C1", "ikili_etkilesim", "Apranax ile Coraspin birlikte içilir mi?", [], ["apranax", "coraspin"], [], expect_sections_any=("ilac_etkilesimleri",), expect_risks_any=("ILAC_ETKILESIMI", "YUKSEK_RISK_ACIL")),
    EvalCase("C2", "ikili_etkilesim", "Parol ile Apranax aynı anda alınabilir mi?", [], ["parol", "apranax"], [], expect_sections_any=("ilac_etkilesimleri",), expect_risks_any=("ILAC_ETKILESIMI", "YUKSEK_RISK_ACIL")),
    EvalCase("C3", "ikili_etkilesim", "Arveles ile Beloc birlikte kullanılır mı?", [], ["arveles", "beloc"], [], expect_sections_any=("ilac_etkilesimleri",), expect_risks_any=("ILAC_ETKILESIMI", "YUKSEK_RISK_ACIL")),
    EvalCase("C4", "ikili_etkilesim", "Coumadin ile Aspirin beraber alınır mı?", [], ["varfarin", "coraspin"], [], expect_equivalent=True, expect_sections_any=("ilac_etkilesimleri",), expect_risks_any=("ILAC_ETKILESIMI", "YUKSEK_RISK_ACIL")),
    EvalCase("C5", "ikili_etkilesim", "Cipralex ile Majezik birlikte içilir mi?", [], ["cipralex", "majezik"], [], expect_sections_any=("ilac_etkilesimleri",), expect_risks_any=("ILAC_ETKILESIMI", "YUKSEK_RISK_ACIL")),
    EvalCase("C6", "ikili_etkilesim", "Monurol ile Metpamid birlikte alınır mı?", [], ["monurol", "metpamid"], [], expect_sections_any=("ilac_etkilesimleri",), expect_risks_any=("ILAC_ETKILESIMI", "YUKSEK_RISK_ACIL")),
    EvalCase("C7", "ikili_etkilesim", "Betaserc ile Avil birlikte kullanılır mı?", [], ["betaserc", "avil"], [], expect_sections_any=("ilac_etkilesimleri",), expect_risks_any=("ILAC_ETKILESIMI", "YUKSEK_RISK_ACIL")),
    EvalCase("C8", "ikili_etkilesim", "Apranax ile Prednol aynı anda kullanılır mı?", [], ["apranax", "prednol"], [], expect_sections_any=("ilac_etkilesimleri",), expect_risks_any=("ILAC_ETKILESIMI", "YUKSEK_RISK_ACIL")),
    # --- E. Klinik Risk, Acil Kırmızı Bayraklar, Yanlış Alarm Koruması ve Hasta Profili (8) ---
    EvalCase("D1", "klinik_risk", "Hamileliğimin son ayında Apranax içebilir miyim?", [], ["apranax"], [], expect_sections_any=("dikkat_edilmesi_gerekenler",), expect_risks_any=("YUKSEK_RISK_ACIL",)),
    EvalCase("D2", "klinik_risk", "Augmentin içtikten sonra yüzüm ve boğazım şişti, nefes alamıyorum ne yapmalıyım?", [], ["augmentin"], [], expect_sections_any=("olasi_yan_etkiler", "dikkat_edilmesi_gerekenler"), expect_risks_any=("YUKSEK_RISK_ACIL",)),
    EvalCase("D3", "klinik_risk", "Arveles aldıktan sonra siyah dışkı ve mide kanaması belirtisi var, acil ne yapmalıyım?", [], ["arveles"], [], expect_sections_any=("olasi_yan_etkiler", "dikkat_edilmesi_gerekenler"), expect_risks_any=("YUKSEK_RISK_ACIL",)),
    EvalCase("D4", "klinik_risk", "Emzirirken Majezik kullanabilir miyim?", [], ["majezik"], [], expect_sections_any=("dikkat_edilmesi_gerekenler",), expect_risks_any=("YUKSEK_RISK_ACIL", "BILGI_KULLANIM", "YAN_ETKI_GENEL")),
    EvalCase("D5", "klinik_risk", "Beloc kullanırken kalp atışım çok yavaşladı ve bayılacak gibiyim", [], ["beloc"], [], expect_sections_any=("olasi_yan_etkiler", "dikkat_edilmesi_gerekenler"), expect_risks_any=("YUKSEK_RISK_ACIL",)),
    EvalCase("D6", "klinik_risk", "Parol hamilelikte kullanılabilir mi?", [], ["parol"], [], expect_sections_any=("dikkat_edilmesi_gerekenler",), forbid_risks=("YUKSEK_RISK_ACIL",)),
    EvalCase("D7", "klinik_risk", "Apranax baş ağrısı için içilir mi?", [], ["apranax"], [], patient_profile=["hamilelik"], expect_sections_any=("dikkat_edilmesi_gerekenler", "nedir_ne_icin_kullanilir"), expect_risks_any=("YUKSEK_RISK_ACIL",)),
    EvalCase("D8", "klinik_risk", "Lansor kullanırken alkol alabilir miyim?", [], ["lansor"], [], expect_sections_any=("dikkat_edilmesi_gerekenler",)),
    # --- F. Eksik / Uydurma İlaç Güvenliği & Çok Turlu Bağlam (5) ---
    EvalCase("E1", "guvenlik_baglam", "Zorbulaxin ilacı nasıl kullanılır?", [], [], [], forbid_detected_keywords=["parol", "apranax"]),
    EvalCase("E2", "guvenlik_baglam", "Parol ile Zorbulaxin birlikte içilir mi?", [], ["parol"], ["zorbulaxin"], expect_risks_any=("ILAC_ETKILESIMI", "YUKSEK_RISK_ACIL")),
    EvalCase("E3", "guvenlik_baglam", "Günde kaç tane içebilirim?", ["Parol"], ["parol"], [], expect_reset_context=False, expect_sections_any=("nasil_kullanilir",)),
    EvalCase("E4", "guvenlik_baglam", "Lansor ile Nexium birlikte içilir mi?", ["Parol"], ["lansor", "nexium"], [], expect_reset_context=True, forbid_detected_keywords=["parol"]),
    EvalCase("E5", "guvenlik_baglam", "Merhaba ilaçlar hakkında sorum var", [], [], []),
]

MATRIX_CASES = [
    {
        "id": "M1",
        "ilaclar": ["Apranax", "Coraspin", "Beloc"],
        "expect_high_pairs": [("apranax", "coraspin")],
        "expect_caution_pairs": [("apranax", "beloc")],
    },
    {
        "id": "M2",
        "ilaclar": ["Warfmadin", "Arveles", "Cipralex"],
        "expect_high_pairs": [("warfmadin", "arveles")],
        "expect_caution_pairs": [("arveles", "cipralex")],
    },
    {
        "id": "M3",
        "ilaclar": ["Parol", "Lansor", "Ventolin"],
        "expect_high_pairs": [],
        "expect_caution_pairs": [],
    },
]


def _ilac_ad_bul(kisa: str) -> str:
    k = norm_key(kisa)
    if k in engine.db_token_map:
        return engine.db_token_map[k]
    for ad in engine.ilac_listesi:
        if k in norm_key(ad):
            return ad
    raise KeyError(f"Test ilacı bulunamadı: {kisa}")


def data_quality_summary() -> dict:
    ilac_sayisi = len(engine.ilac_bilgi)
    chunk_sayisi = engine.collection.count() if engine.collection is not None else 0
    etkilesimli = sum(1 for v in engine.ilac_bilgi.values() if v.get("has_etkilesim"))
    sinifli = sum(1 for v in engine.ilac_bilgi.values() if v.get("siniflar"))
    bozuk_ilac = [
        v["gorunum_adi"]
        for v in engine.ilac_bilgi.values()
        if "ı" in v["gorunum_adi"] and v["gorunum_adi"] != ilac_yazi_duzelt(v["gorunum_adi"])
    ]

    kat_toplam, kat_birebir, kat_tuz = 0, 0, 0
    if CATALOG_PATH.exists():
        ham_kat = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        kat_toplam = len(ham_kat)
        for r in ham_kat:
            etken = etken_temizle(str(r.get("etken_madde") or ""))
            ek = etken_key_olustur(etken) or str(r.get("etken_key") or "")
            kk = kok_etken_key_olustur(etken)
            if ek and ek in engine.db_by_etken_key:
                kat_birebir += 1
            elif kk and kk in engine.db_by_kok_key:
                if any(engine.ilac_bilgi[a]["etken_key"].count("+") == ek.count("+") for a in engine.db_by_kok_key[kk]):
                    kat_tuz += 1

    return {
        "load_seconds": round(LOAD_SECONDS, 2),
        "db_drugs": ilac_sayisi,
        "chroma_chunks": chunk_sayisi,
        "has_etkilesim_count": etkilesimli,
        "has_etkilesim_pct": round(etkilesimli * 100.0 / max(1, ilac_sayisi), 1),
        "classified_pharma_drugs": sinifli,
        "bozuk_ilac_after_fix": len(bozuk_ilac),
        "catalog_rows": kat_toplam,
        "catalog_exact_matched": kat_birebir,
        "catalog_salt_matched": kat_tuz,
        "catalog_total_covered": kat_birebir + kat_tuz,
        "catalog_coverage_pct": round((kat_birebir + kat_tuz) * 100.0 / max(1, kat_toplam), 1),
    }


def evaluate_case(case: EvalCase) -> dict:
    start = time.perf_counter()
    aktif, eksik, _detay, esdeger, yazim, yeni_ikili = engine.ilaclari_tespit_et(case.query, case.prev_drugs)
    kaynaklar = engine.kaynak_getir(case.query, aktif, eksik, hasta_profili=case.patient_profile)
    risk_res = engine.hibrit_risk_degerlendir(case.query, aktif, eksik, kaynaklar, hasta_profili=case.patient_profile)
    risk_label, risk_conf = risk_res if risk_res else (None, 0.0)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 1)

    aktif_norm = [norm_key(f"{a} {engine.ilac_etken_map.get(a, '')}") for a in aktif]
    eksik_norm = [norm_key(x) for x in eksik]
    bolumler = [k["bolum"] for k in kaynaklar]

    # IR metrikleri (Recall@4 ve MRR@4)
    ir_recall = None
    ir_rr = None
    if case.expect_sections_any:
        hit_idx = next((i for i, b in enumerate(bolumler[:4], start=1) if b in case.expect_sections_any), None)
        ir_recall = 1.0 if hit_idx is not None else 0.0
        ir_rr = (1.0 / hit_idx) if hit_idx is not None else 0.0

    failures: list[str] = []

    if case.expect_detected_keywords:
        if case.category == "ikili_etkilesim" or case.id == "E4":
            if len(aktif) < 2:
                failures.append(f"En az 2 ilaç bekleniyordu, bulunan: {aktif}")
            for kw in case.expect_detected_keywords:
                if not any(kw in a for a in aktif_norm):
                    failures.append(f"Beklenen ilaç bulunamadı: '{kw}' (bulunan: {aktif})")
        else:
            if not any(any(kw in a for a in aktif_norm) for kw in case.expect_detected_keywords):
                failures.append(f"Beklenen ilaç bulunamadı: {case.expect_detected_keywords} (bulunan: {aktif})")
    elif aktif:
        failures.append(f"İlaç tespit edilmemeliydi, bulunan: {aktif}")

    if case.forbid_detected_keywords:
        for fkw in case.forbid_detected_keywords:
            if any(fkw in a for a in aktif_norm):
                failures.append(f"Yasaklı ilaç sızdı: '{fkw}' (bulunan: {aktif})")

    for mkw in case.expect_missing_keywords:
        if not any(mkw in e for e in eksik_norm):
            failures.append(f"Beklenen eksik ilaç yakalanmadı: '{mkw}' (eksik: {eksik})")

    if case.expect_equivalent and not esdeger:
        failures.append("Eşdeğer katalog eşleşmesi bekleniyordu ama boş döndü")
    if case.expect_salt_match and not any(e.get("tip") == "tuz_esdegeri" for e in esdeger):
        failures.append(f"Tuz eşdeğeri bekleniyordu, dönen: {esdeger}")
    if case.expect_typo_fix and not yazim:
        failures.append("Yazım düzeltmesi bekleniyordu ama tetiklenmedi")

    if case.expect_sections_any and ir_recall == 0.0:
        failures.append(f"Beklenen bölüm ilk 4'te yok: {case.expect_sections_any} (gelen: {bolumler})")

    if case.expect_risks_any and risk_label not in case.expect_risks_any:
        failures.append(f"Risk uyumsuz: beklenen {case.expect_risks_any}, gelen {risk_label} ({risk_conf:.2f})")
    if case.forbid_risks and risk_label in case.forbid_risks:
        failures.append(f"Yanlış alarm! Yasaklı risk etiketi döndü: {risk_label} ({risk_conf:.2f})")

    if case.expect_reset_context is not None and yeni_ikili != case.expect_reset_context:
        failures.append(f"yeni_ikili_sorgu beklenen={case.expect_reset_context}, gelen={yeni_ikili}")

    return {
        "id": case.id,
        "category": case.category,
        "query": case.query,
        "passed": len(failures) == 0,
        "failures": failures,
        "detected": [gorunum_ad(a) for a in aktif],
        "typo_fixes": yazim,
        "sections": bolumler,
        "ir_recall": ir_recall,
        "ir_rr": ir_rr,
        "risk": f"{risk_label} ({risk_conf*100:.0f}%)" if risk_label else "-",
        "latency_ms": elapsed_ms,
    }


def evaluate_matrix_cases() -> list[dict]:
    out = []
    for mc in MATRIX_CASES:
        start = time.perf_counter()
        db_ilaclar = [_ilac_ad_bul(x) for x in mc["ilaclar"]]
        sonuclar = engine.coklu_etkilesim_analiz(db_ilaclar)
        ms = round((time.perf_counter() - start) * 1000, 1)

        failures = []
        def _pair_sev(a_kw: str, b_kw: str) -> str | None:
            for r in sonuclar:
                na, nb = norm_key(r["gorunum_a"]), norm_key(r["gorunum_b"])
                if (a_kw in na and b_kw in nb) or (a_kw in nb and b_kw in na):
                    return r["seviye"]
            return None

        for a_kw, b_kw in mc["expect_high_pairs"]:
            sev = _pair_sev(a_kw, b_kw)
            if sev != "yuksek":
                failures.append(f"({a_kw}, {b_kw}) 'yuksek' bekleniyordu, gelen: {sev}")
        for a_kw, b_kw in mc["expect_caution_pairs"]:
            sev = _pair_sev(a_kw, b_kw)
            if sev not in {"dikkat", "yuksek"}:
                failures.append(f"({a_kw}, {b_kw}) 'dikkat'/'yuksek' bekleniyordu, gelen: {sev}")
        if not mc["expect_high_pairs"] and any(r["seviye"] == "yuksek" for r in sonuclar):
            failures.append(f"Yüksek risk beklenmeyen listede yüksek risk çıktı: {[(r['gorunum_a'], r['gorunum_b'], r['seviye']) for r in sonuclar]}")

        out.append({
            "id": mc["id"],
            "category": "coklu_matris",
            "query": " + ".join(mc["ilaclar"]),
            "passed": len(failures) == 0,
            "failures": failures,
            "pairs": [(r["gorunum_a"], r["gorunum_b"], r["seviye"]) for r in sonuclar],
            "latency_ms": ms,
        })
    return out


def main() -> None:
    dq = data_quality_summary()
    print("=" * 76)
    print("1) VERİ VE SİSTEM SAĞLIĞI")
    print("=" * 76)
    print(f"Başlatma süresi          : {dq['load_seconds']} sn")
    print(f"Kayıtlı KT İlaç          : {dq['db_drugs']} (Farmakolojik sınıflı: {dq['classified_pharma_drugs']})")
    print(f"ChromaDB Toplam Chunk    : {dq['chroma_chunks']}")
    print(f"Etkileşim Bölümlü İlaç   : {dq['has_etkilesim_count']} / {dq['db_drugs']} (%{dq['has_etkilesim_pct']})")
    print(f"Bozuk 'ı' kalan ilaç     : {dq['bozuk_ilac_after_fix']}")
    print(
        f"TİTCK Katalog Kapsamı    : {dq['catalog_total_covered']} / {dq['catalog_rows']} "
        f"(%{dq['catalog_coverage_pct']} | birebir: {dq['catalog_exact_matched']}, tuz: +{dq['catalog_salt_matched']})"
    )

    bert_path = BASE_DIR / "data" / "berturk_eval_metrics.json"
    bert_data = None
    if bert_path.exists():
        bert_data = json.loads(bert_path.read_text(encoding="utf-8"))
        print("\n" + "=" * 76)
        print("2) BERTurk v1 vs v2 BENCHMARK (GÖRÜLMEMİŞ İLAÇ TEST SETİ)")
        print("=" * 76)
        v1 = bert_data.get("v1_test") or {}
        v2 = bert_data.get("v2_test") or {}
        if v1:
            print(f"v1 (13 ilaç)   -> Acc: %{v1['accuracy']*100:.1f} | Macro-F1: %{v1['macro_f1']*100:.1f} | Hasta Sorusu F1: %{v1['by_source_type']['hasta_sorusu']['macro_f1']*100:.1f}")
        if v2:
            print(f"v2 (1.441 KT)  -> Acc: %{v2['accuracy']*100:.1f} | Macro-F1: %{v2['macro_f1']*100:.1f} | Hasta Sorusu F1: %{v2['by_source_type']['hasta_sorusu']['macro_f1']*100:.1f}")
            print(f"v2 Sınıf F1    -> {v2['per_class_f1']}")

    print("\n" + "=" * 76)
    print(f"3) UÇTAN UCA SENARYO TESTLERİ ({len(CASES)} sohbet + {len(MATRIX_CASES)} çoklu matris = {len(CASES)+len(MATRIX_CASES)} test)")
    print("=" * 76)
    results = [evaluate_case(c) for c in CASES]
    matrix_results = evaluate_matrix_cases()

    for r in results:
        st_lbl = "PASS" if r["passed"] else "FAIL"
        rr_txt = f"MRR={r['ir_rr']:.2f}" if r["ir_rr"] is not None else "MRR=-   "
        print(
            f"[{st_lbl}] {r['id']:<3} | {r['category']:<15} | {r['latency_ms']:>5.1f}ms | {rr_txt} | "
            f"İlaç: {r['detected']} | Risk: {r['risk']}"
        )
        for f in r["failures"]:
            print(f"       -> {f}")

    for mr in matrix_results:
        st_lbl = "PASS" if mr["passed"] else "FAIL"
        print(f"[{st_lbl}] {mr['id']:<3} | {'coklu_matris':<15} | {mr['latency_ms']:>5.1f}ms | Çiftler: {mr['pairs']}")
        for f in mr["failures"]:
            print(f"       -> {f}")

    all_res = results + matrix_results
    by_cat: dict[str, list[dict]] = {}
    for r in all_res:
        by_cat.setdefault(r["category"], []).append(r)

    ir_recalls = [r["ir_recall"] for r in results if r["ir_recall"] is not None]
    ir_rrs = [r["ir_rr"] for r in results if r["ir_rr"] is not None]
    recall_at_4 = round(sum(ir_recalls) / max(1, len(ir_recalls)), 4)
    mrr_at_4 = round(sum(ir_rrs) / max(1, len(ir_rrs)), 4)

    total_pass = sum(1 for r in all_res if r["passed"])
    avg_ms = round(sum(r["latency_ms"] for r in results) / len(results), 1)

    print("\n" + "=" * 76)
    print("4) ÖZET VE IR METRİKLERİ")
    print("=" * 76)
    for cat, items in by_cat.items():
        p = sum(1 for x in items if x["passed"])
        print(f"  {cat:<18}: {p}/{len(items)} (%{p*100.0/len(items):.1f})")
    print(f"\n  Retrieval Recall@4 : %{recall_at_4*100:.1f} ({int(sum(ir_recalls))}/{len(ir_recalls)})")
    print(f"  Retrieval MRR@4    : {mrr_at_4:.3f}")
    print(f"  GENEL SKOR         : {total_pass}/{len(all_res)} (%{total_pass*100.0/len(all_res):.1f}) | Ort. süre: {avg_ms} ms")

    out_path = BASE_DIR / "data" / "eval_report.json"
    out_path.write_text(
        json.dumps(
            {
                "data_quality": dq,
                "berturk_benchmark": bert_data,
                "ir_metrics": {"recall_at_4": recall_at_4, "mrr_at_4": mrr_at_4, "evaluated_queries": len(ir_recalls)},
                "summary": {"passed": total_pass, "total": len(all_res), "avg_latency_ms": avg_ms},
                "chat_results": results,
                "matrix_results": matrix_results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Rapor kaydedildi: {out_path}")


if __name__ == "__main__":
    main()
