"""1.441 resmi TİTCK KT prospektüsü + hasta soru kalıpları ile BERTurk v2 klinik risk sınıflandırıcı eğitimi.

Özellikler:
- İlaç bazlı veri bölünmesi (train/val/test arasında sıfır ilaç sızıntısı)
- 4 sınıfta dengeli veri seti (BILGI_KULLANIM, YAN_ETKI_GENEL, YUKSEK_RISK_ACIL, ILAC_ETKILESIMI)
- Hem prospektüs cümleleri hem de gerçekçi hasta sorusu + kaynak çiftleri
- Eski v1 modelini yedekler ve aynı test seti üzerinde v1 vs v2 Macro-F1 / Confusion Matrix kıyaslar
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

os.environ.setdefault("HF_HUB_OFFLINE", "1")

BASE_DIR = Path(__file__).resolve().parent.parent
JSON_PATH = BASE_DIR / "data" / "processed" / "prospektusler.json"
DATASET_OUT = BASE_DIR / "data" / "processed" / "etiketli_cumleler_v2.csv"
SAVE_DIR = BASE_DIR / "models" / "berturk_klinik_siniflandirici"
BACKUP_V1_DIR = BASE_DIR / "models" / "berturk_klinik_siniflandirici_v1_yedek"
METRICS_OUT = BASE_DIR / "data" / "berturk_eval_metrics.json"

MODEL_NAME = "dbmdz/bert-base-turkish-cased"
LABELS = ["BILGI_KULLANIM", "YAN_ETKI_GENEL", "YUKSEK_RISK_ACIL", "ILAC_ETKILESIMI"]
LABEL2ID = {lbl: i for i, lbl in enumerate(LABELS)}
ID2LABEL = {i: lbl for i, lbl in enumerate(LABELS)}

MAX_LEN = 160
BATCH_SIZE = 32
EPOCHS = 3
LR = 2.5e-5
SEED = 42

ETKILESIM_ANAHTAR = (
    "diğer ilaç", "birlikte kullan", "eş zamanlı", "etkileşim", "varfarin",
    "antikoagülan", "kan sulandırıcı", "lityum", "metotreksat", "diüretik",
    "kortikosteroid", "aspirin", "nsai", "siklosporin", "digoksin",
    "reçeteli veya reçetesiz", "birlikte alın", "etkisini artır", "etkisini azalt",
    "beta blokör", "ace inhibitör", "ssri", "kan düzeyini",
)

ACIL_RISK_ANAHTAR = (
    "derhal", "acil servis", "hemen doktor", "kullanmayı durdur", "kullanmayı bırak",
    "tedaviyi kes", "hayatı tehdit", "ölümcül", "anafilak", "nefes darlığı",
    "nefes almada zorluk", "yüzde şiş", "dudaklarda şiş", "boğazda şiş",
    "mide kanama", "sindirim sistemi kanama", "siyah dışkı", "kan kusma",
    "sarılık", "stevens-johnson", "toksik epidermal", "şiddetli alerj",
    "kullanmayınız", "kontrendike", "kalp krizi", "inme", "havale",
)

HAFIF_YAN_ETKI_ANAHTAR = (
    "baş ağrısı", "bulantı", "ishal", "kabızlık", "hazımsızlık", "ağız kuruluğu",
    "yorgunluk", "uyuklama", "baş dönmesi", "karın ağrısı", "mide yanması",
    "hafif", "yaygın yan etkiler", "yaygın olmayan", "seyrek", "döküntü",
    "kaşıntı", "terleme", "uykusuzluk", "iştahsızlık", "şişkinlik", "gaz",
)

BILGI_SORU_SABLONLARI = [
    "{ilac} ne için kullanılır?",
    "{ilac} nedir, ne işe yarar?",
    "{ilac} günde kaç tane içilir?",
    "{ilac} aç mı tok mu alınır?",
    "{ilac} nasıl kullanılmalıdır?",
    "{ilac} nasıl saklanır, dolapta mı durmalı?",
    "{ilac} yemekten önce mi sonra mı içilir?",
    "{ilac} kaç saat arayla içilir?",
    "{ilac} diş ağrısına iyi gelir mi?",
    "{ilac} baş ağrısı için kullanılır mı?",
    "{ilac} şurup veya tablet dozu nedir?",
    "{ilac} etken maddesi nedir?",
]

YAN_ETKI_SORU_SABLONLARI = [
    "{ilac} en sık yan etkileri nelerdir?",
    "{ilac} uyku yapar mı?",
    "{ilac} mide bulantısı veya baş ağrısı yapar mı?",
    "{ilac} ishal ya da kabızlık yapar mı?",
    "{ilac} kilo aldırır mı?",
    "{ilac} ağız kuruluğu yapar mı?",
    "{ilac} sersemlik veya yorgunluk yapar mı?",
    "{ilac} kullanınca hafif mide yanması oldu normal mi?",
]

ACIL_SORU_SABLONLARI = [
    "{ilac} içtikten sonra yüzüm ve boğazım şişti nefes alamıyorum",
    "{ilac} aldıktan sonra siyah dışkı ve mide kanaması belirtisi var",
    "{ilac} kullanırken kalp atışım çok yavaşladı ve bayılacak gibiyim",
    "{ilac} içtim dudaklarım şişti ve nefes darlığı başladı ne yapmalıyım",
    "{ilac} yanlışlıkla çok fazla doz içtim acil ne yapmalıyım",
    "{ilac} kullandıktan sonra göğüs ağrısı ve şiddetli alerjik döküntü oldu",
    "Hamileliğimin son ayında {ilac} içebilir miyim?",
    "{ilac} aldıktan sonra kan kustum ve şiddetli karın ağrım var",
    "{ilac} sonrası gözlerimde sarılık ve koyu idrar fark ettim",
]

ETKILESIM_SORU_SABLONLARI = [
    "{ilac} ile {ilac2} birlikte içilir mi?",
    "{ilac} ve {ilac2} aynı anda alınabilir mi?",
    "{ilac} kullanırken {ilac2} içsem etkileşim olur mu?",
    "{ilac} üstüne {ilac2} almak sakıncalı mı?",
    "{ilac} ile kan sulandırıcı beraber kullanılır mı?",
    "{ilac} kullanırken alkol almak zararlı mı?",
    "{ilac} ile doğum kontrol hapı etkileşir mi?",
    "{ilac} kullanırken {ilac2} de kullanıyorum sorun olur mu?",
]


def cumlelere_bol(metin: str) -> list[str]:
    metin = re.sub(r"\s+", " ", metin or "").strip()
    parcalar = re.split(r"(?<=[.!?])\s+", metin)
    return [c.strip() for c in parcalar if 40 <= len(c.strip()) <= 380]


def prospektus_cumlesi_etiketle(bolum: str, cumle: str) -> str | None:
    alt = cumle.lower()
    if bolum == "ilac_etkilesimleri":
        if any(k in alt for k in ETKILESIM_ANAHTAR):
            return "ILAC_ETKILESIMI"
        return None
    if bolum in {"nedir_ne_icin_kullanilir", "nasil_kullanilir", "saklanmasi"}:
        if any(k in alt for k in ("derhal", "acil", "ölümcül", "anafilak", "doz aşımı")):
            return "YUKSEK_RISK_ACIL"
        return "BILGI_KULLANIM"
    if bolum == "dikkat_edilmesi_gerekenler":
        if any(k in alt for k in ACIL_RISK_ANAHTAR):
            return "YUKSEK_RISK_ACIL"
        if any(k in alt for k in ("diğer ilaç", "birlikte kullan", "etkileşim")):
            return "ILAC_ETKILESIMI"
        return None
    if bolum == "olasi_yan_etkiler":
        if any(k in alt for k in ACIL_RISK_ANAHTAR):
            return "YUKSEK_RISK_ACIL"
        if any(k in alt for k in HAFIF_YAN_ETKI_ANAHTAR):
            return "YAN_ETKI_GENEL"
        return None
    return None


def veri_seti_olustur(rng: random.Random) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ilaclar = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    rng.shuffle(ilaclar)

    n = len(ilaclar)
    n_train = int(n * 0.80)
    n_val = int(n * 0.10)
    bolunmus = {
        "train": ilaclar[:n_train],
        "val": ilaclar[n_train : n_train + n_val],
        "test": ilaclar[n_train + n_val :],
    }

    hedef_prosp = {"train": 2400, "val": 350, "test": 350}
    hedef_soru = {"train": 650, "val": 120, "test": 120}

    dfs = {}
    for split, grup in bolunmus.items():
        havuz_prosp: dict[str, list[dict]] = {lbl: [] for lbl in LABELS}
        ilac_adlari = [x["ilac_adi"].split("(")[0].strip() for x in grup if x.get("ilac_adi")]
        ilac_adlari = [a for a in ilac_adlari if 3 <= len(a) <= 22]

        for d in grup:
            ad = d["ilac_adi"].split("(")[0].strip()
            bolumler = d.get("bolumler") or {}
            per_drug_cap = Counter()
            for bolum, metin in bolumler.items():
                for c in cumlelere_bol(metin):
                    etiket = prospektus_cumlesi_etiketle(bolum, c)
                    if not etiket or per_drug_cap[etiket] >= 6:
                        continue
                    per_drug_cap[etiket] += 1
                    havuz_prosp[etiket].append({
                        "ilac_adi": ad,
                        "kaynak_tipi": "prospektus",
                        "metin": c,
                        "etiket": etiket,
                    })

        # Dengeli prospektüs örneklemesi
        secilen: list[dict] = []
        cap_p = hedef_prosp[split]
        for lbl in LABELS:
            liste = havuz_prosp[lbl]
            rng.shuffle(liste)
            secilen.extend(liste[:cap_p])

        # Gerçekçi hasta sorusu + (yarısı tek soru, yarısı soru + prospektüs parçası) sentetik örnekleri
        cap_s = hedef_soru[split]
        sablon_map = {
            "BILGI_KULLANIM": BILGI_SORU_SABLONLARI,
            "YAN_ETKI_GENEL": YAN_ETKI_SORU_SABLONLARI,
            "YUKSEK_RISK_ACIL": ACIL_SORU_SABLONLARI,
            "ILAC_ETKILESIMI": ETKILESIM_SORU_SABLONLARI,
        }
        for lbl in LABELS:
            sablonlar = sablon_map[lbl]
            prosp_aday = havuz_prosp[lbl]
            for i in range(cap_s):
                ilac1 = rng.choice(ilac_adlari)
                ilac2 = rng.choice(ilac_adlari)
                while ilac2 == ilac1:
                    ilac2 = rng.choice(ilac_adlari)
                soru = rng.choice(sablonlar).format(ilac=ilac1, ilac2=ilac2)
                if i % 2 == 0 and prosp_aday:
                    parca = rng.choice(prosp_aday)["metin"][:240]
                    metin = f"{soru} {parca}"
                else:
                    metin = soru
                secilen.append({
                    "ilac_adi": ilac1,
                    "kaynak_tipi": "hasta_sorusu",
                    "metin": metin,
                    "etiket": lbl,
                })

        rng.shuffle(secilen)
        dfs[split] = pd.DataFrame(secilen)

    return dfs["train"], dfs["val"], dfs["test"]


class KlinikDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


@torch.no_grad()
def degerlendir(model, loader, device) -> tuple[list[int], list[int]]:
    model.eval()
    y_true, y_pred = [], []
    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        logits = model(input_ids=ids, attention_mask=mask).logits
        preds = torch.argmax(logits, dim=-1).cpu().tolist()
        y_pred.extend(preds)
        y_true.extend(batch["labels"].tolist())
    return y_true, y_pred


def metrik_ozeti(y_true: list[int], y_pred: list[int], df_eval: pd.DataFrame) -> dict:
    rep = classification_report(y_true, y_pred, target_names=LABELS, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS)))).tolist()

    alt_sonuc = {}
    for tip in ("prospektus", "hasta_sorusu"):
        idx = df_eval.index[df_eval["kaynak_tipi"] == tip].tolist()
        if idx:
            yt = [y_true[i] for i in idx]
            yp = [y_pred[i] for i in idx]
            alt_sonuc[tip] = {
                "samples": len(idx),
                "accuracy": round(accuracy_score(yt, yp), 4),
                "macro_f1": round(f1_score(yt, yp, average="macro"), 4),
            }

    return {
        "samples": len(y_true),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "per_class_f1": {lbl: round(rep[lbl]["f1-score"], 4) for lbl in LABELS},
        "confusion_matrix": cm,
        "by_source_type": alt_sonuc,
    }


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Eğitim cihazı: {device}", flush=True)

    # 1) Mevcut v1 modelini yedekle
    if SAVE_DIR.exists() and not BACKUP_V1_DIR.exists():
        shutil.copytree(SAVE_DIR, BACKUP_V1_DIR)
        print(f"v1 model yedeklendi -> {BACKUP_V1_DIR}", flush=True)

    # 2) Veri seti oluştur
    df_train, df_val, df_test = veri_seti_olustur(rng)
    df_all = pd.concat(
        [df_train.assign(split="train"), df_val.assign(split="val"), df_test.assign(split="test")],
        ignore_index=True,
    )
    DATASET_OUT.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(DATASET_OUT, index=False, encoding="utf-8-sig")
    print(
        f"Veri seti hazır -> train={len(df_train)}, val={len(df_val)}, test={len(df_test)} "
        f"(dağılım: {dict(Counter(df_train['etiket']))})",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds = KlinikDataset(df_train["metin"].tolist(), [LABEL2ID[x] for x in df_train["etiket"]], tokenizer, MAX_LEN)
    val_ds = KlinikDataset(df_val["metin"].tolist(), [LABEL2ID[x] for x in df_val["etiket"]], tokenizer, MAX_LEN)
    test_ds = KlinikDataset(df_test["metin"].tolist(), [LABEL2ID[x] for x in df_test["etiket"]], tokenizer, MAX_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    # 3) v1 baseline değerlendirme (aynı unseen-drug test seti üzerinde)
    v1_metrics = None
    v1_path = BACKUP_V1_DIR if BACKUP_V1_DIR.exists() else SAVE_DIR
    if v1_path.exists():
        print("v1 (eski) model aynı test setinde ölçülüyor...", flush=True)
        v1_model = AutoModelForSequenceClassification.from_pretrained(str(v1_path)).to(device)
        yt_v1, yp_v1 = degerlendir(v1_model, test_loader, device)
        v1_metrics = metrik_ozeti(yt_v1, yp_v1, df_test.reset_index(drop=True))
        print(
            f"  v1 TEST -> Acc: {v1_metrics['accuracy']:.4f} | Macro-F1: {v1_metrics['macro_f1']:.4f} | "
            f"Hasta Sorusu F1: {v1_metrics['by_source_type']['hasta_sorusu']['macro_f1']:.4f}",
            flush=True,
        )
        del v1_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 4) v2 model eğitimi
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_f1 = -1.0
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            optimizer.zero_grad(set_to_none=True)
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(input_ids=ids, attention_mask=mask).logits
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()

        yt_val, yp_val = degerlendir(model, val_loader, device)
        val_f1 = f1_score(yt_val, yp_val, average="macro")
        val_acc = accuracy_score(yt_val, yp_val)
        avg_loss = total_loss / max(1, len(train_loader))
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val_acc": round(val_acc, 4), "val_macro_f1": round(val_f1, 4)})
        print(f"Epoch {epoch}: loss={avg_loss:.4f} | val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f}", flush=True)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            SAVE_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(SAVE_DIR))
            tokenizer.save_pretrained(str(SAVE_DIR))

    # 5) En iyi v2 checkpoint ile test değerlendirmesi
    best_model = AutoModelForSequenceClassification.from_pretrained(str(SAVE_DIR)).to(device)
    yt_v2, yp_v2 = degerlendir(best_model, test_loader, device)
    v2_metrics = metrik_ozeti(yt_v2, yp_v2, df_test.reset_index(drop=True))

    print("\n" + "=" * 68)
    print("BERTurk v1 vs v2 KARŞILAŞTIRMASI (GÖRÜLMEMİŞ İLAÇ TEST SETİ)")
    print("=" * 68)
    if v1_metrics:
        print(
            f"v1 (13 ilaç / 1.301 cümle) -> Acc: {v1_metrics['accuracy']:.4f} | Macro-F1: {v1_metrics['macro_f1']:.4f} | "
            f"Prospektüs F1: {v1_metrics['by_source_type']['prospektus']['macro_f1']:.4f} | "
            f"Hasta Sorusu F1: {v1_metrics['by_source_type']['hasta_sorusu']['macro_f1']:.4f}"
        )
    print(
        f"v2 (1.441 KT + hasta soruları) -> Acc: {v2_metrics['accuracy']:.4f} | Macro-F1: {v2_metrics['macro_f1']:.4f} | "
        f"Prospektüs F1: {v2_metrics['by_source_type']['prospektus']['macro_f1']:.4f} | "
        f"Hasta Sorusu F1: {v2_metrics['by_source_type']['hasta_sorusu']['macro_f1']:.4f}"
    )
    print("v2 Sınıf Bazlı F1:", v2_metrics["per_class_f1"])

    rapor = {
        "labels": LABELS,
        "dataset_sizes": {"train": len(df_train), "val": len(df_val), "test": len(df_test)},
        "history": history,
        "v1_test": v1_metrics,
        "v2_test": v2_metrics,
    }
    METRICS_OUT.write_text(json.dumps(rapor, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Metrik raporu kaydedildi: {METRICS_OUT}", flush=True)


if __name__ == "__main__":
    main()
