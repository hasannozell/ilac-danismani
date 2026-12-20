import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import chromadb
import torch
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

try:
    import pymupdf as fitz
except ImportError:
    import fitz

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw_pdfs_titck"
MANIFEST_PATH = RAW_DIR / "manifest.json"
PROCESSED_JSON = BASE_DIR / "data" / "processed" / "prospektusler.json"
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"
SKIPPED_LOG = BASE_DIR / "data" / "ingest_titck_atlananlar.txt"

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = "prospektusler"
BATCH_SIZE = 200

CEKIRDEK_13 = [
    "apranax", "arveles", "augmentin", "beloc", "coraspin", "dolorex",
    "katarin", "lansor", "majezik", "nexium", "nurofen", "parol", "ventolin",
]

TR_LOWER_MAP = str.maketrans(
    "ABCÇDEFGĞHIİJKLMNOÖPQRSŞTUÜVWXYZ",
    "abcçdefgğhıijklmnoöpqrsştuüvwxyz",
)
TR_UPPER_MAP = str.maketrans(
    "abcçdefgğhıijklmnoöpqrsştuüvwxyz",
    "ABCÇDEFGĞHIİJKLMNOÖPQRSŞTUÜVWXYZ",
)
TR_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")

AYIRT_EDICI_EKLER = {
    "plus", "fort", "forte", "extra", "duo", "cold", "hot",
    "rapid", "retard", "max", "pro", "junior", "pediatrik",
    "sr", "xr", "cr", "mr", "er", "od", "lp", "krem", "jel",
    "sprey", "damla", "surup", "şurup", "sase", "saşe",
}
BOLUM_DESENLERI = [
    (
        "nedir_ne_icin_kullanilir",
        r"(?:^|\n)\s*1\.\s*(?:[^\n]{0,120}\n)?[^\n]{0,120}?(?:nedir\s+ve\s+(?:ne\s+i[çc]in|ni[çc]in)\s+kullan[ıi]l[ıi]r|nedir\s+ve\s+ne\s+i[çc]in)\??",
    ),
    (
        "dikkat_edilmesi_gerekenler",
        r"(?:^|\n)\s*2\.\s*(?:[^\n]{0,120}\n)?[^\n]{0,140}?(?:dikkat\s+(?:edilmesi|etmeniz|etmemiz)\s+gerekenler|kullanmadan\s+[öo]nce)",
    ),
    (
        "nasil_kullanilir",
        r"(?:^|\n)\s*3\.\s*(?:[^\n]{0,120}\n)?[^\n]{0,120}?nas[ıi]l\s+kullan[ıi]l[ıi]r\??",
    ),
    (
        "olasi_yan_etkiler",
        r"(?:^|\n)\s*4\.\s*(?:[^\n]{0,40}\n)?\s*olas[ıi]\s+yan\s+etkiler",
    ),
    (
        "saklanmasi",
        r"(?:^|\n)\s*5\.\s*(?:[^\n]{0,120}\n)?[^\n]{0,120}?saklanmas[ıi]",
    ),
]

ETKILESIM_BASLIK_RE = re.compile(
    r"(?:^|\n)\s*di[ğg]er\s+ila[çc](?:lar(?:la|\s+ile)?|larla)\s+"
    r"(?:(?:ile\s+)?(?:[^\n]{1,45}\s+)?bir[lI1i]ikt[ec]\s+kullan[ıi]m[ıir]?|"
    r"kullan[ıi]m[ıir]?|"
    r"ve\s+[^\n]{2,40})",
    flags=re.IGNORECASE,
)

# Etken madde / prospektüs adlarında gerçekten noktasız 'ı' içeren Türkçe sözcükler
TURKCE_NOKTASIZ_I_KELIMELER = {
    "aşı", "aşısı", "ağacı", "ağır", "altın", "arı", "arıtılmış", "ayrılmış",
    "bağlı", "balık", "buzağı", "çınar", "çıkarılmış", "dış", "fındık",
    "fıstık", "ıhlamur", "ılık", "ısırgan", "ısıtılmış", "kabuğu", "karışım",
    "karışımı", "karşımı", "katı", "katranı", "kına", "kırk", "kırmızı",
    "kısa", "kısmi", "kıyılmış", "kızıl", "kurutulmuş", "mısır", "parçalanmış",
    "saflaştırılmış", "sakız", "sarı", "sarımsak", "sarmaşığı", "sığır",
    "sığla", "sıvı", "tarçın", "tıbbi", "yaprağı", "yağı", "yılan", "zayıflatılmış",
}


def ilac_yazi_duzelt(text: str) -> str:
    """Büyük ASCII 'I' -> 'ı' dönüşümünden kaynaklanan bozuk Latin ilaç/etken yazımlarını düzeltir."""
    if not text or "ı" not in text:
        return text

    def _kelime_duzelt(m: re.Match) -> str:
        kelime = m.group(0)
        if "ı" not in kelime:
            return kelime
        alt = tr_lower(kelime)
        if alt in TURKCE_NOKTASIZ_I_KELIMELER or alt.endswith(("lığı", "ağı", "ığı", "tılmış", "rılmış", "yılmış")):
            return kelime
        return kelime.replace("ı", "i")

    duzeltilmis = re.sub(r"[A-Za-zÇĞİÖŞÜçğıöşü]+", _kelime_duzelt, text)
    duzeltilmis = re.sub(r"\(([^()]+)\)\s*\(\1\)", r"(\1)", duzeltilmis, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", duzeltilmis).strip()


def tr_lower(text: str) -> str:
    return (text or "").translate(TR_LOWER_MAP).replace("\u0307", "")


def tr_title(text: str) -> str:
    parcalar = []
    for kelime in (text or "").split():
        alt = tr_lower(kelime)
        if not alt:
            continue
        parcalar.append(alt[0].translate(TR_UPPER_MAP) + alt[1:])
    return " ".join(parcalar)


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", tr_lower(text).translate(TR_ASCII)).strip("_") or "ilac"


def metin_temizle(text: str) -> str:
    text = text.replace("\xa0", " ").replace("\u200b", "")
    text = re.sub(r"([a-zçğıöşüA-ZÇĞİÖŞÜ])-\n([a-zçğıöşü])", r"\1\2", text)
    text = re.sub(r"(?im)^\s*(?:sayfa\s*)?\d+\s*(?:/\s*\d+)?\s*$", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def bolumlere_ayir(tam_metin: str) -> dict[str, str]:
    arama_baslangic = 0
    toc_sonu = re.search(r"yer\s+almaktad[ıi]r\.?", tam_metin[:4500], flags=re.IGNORECASE)
    if toc_sonu:
        arama_baslangic = toc_sonu.end()

    bulunanlar = []
    imlec = arama_baslangic
    for anahtar, desen in BOLUM_DESENLERI:
        eslesmeler = list(re.finditer(desen, tam_metin[imlec:], flags=re.IGNORECASE))
        if eslesmeler:
            eslesme = eslesmeler[0]
            gercek_bas = imlec + eslesme.start()
            gercek_son = imlec + eslesme.end()
        else:
            # Sadece TOC sonrası gövdede (veya TOC yoksa tüm metinde) ara; TOC içine geri dönme
            govde_bas = arama_baslangic
            tum = list(re.finditer(desen, tam_metin[govde_bas:], flags=re.IGNORECASE))
            if not tum:
                continue
            eslesme = tum[-1] if (arama_baslangic == 0 and len(tum) >= 2) else tum[0]
            gercek_bas = govde_bas + eslesme.start()
            gercek_son = govde_bas + eslesme.end()

        if bulunanlar and gercek_bas <= bulunanlar[-1][1]:
            continue
        bulunanlar.append((anahtar, gercek_bas, gercek_son))
        imlec = gercek_son

    if not bulunanlar:
        return {"genel_bilgi": tam_metin} if len(tam_metin) >= 200 else {}

    bolumler = {}
    for i, (anahtar, _, icerik_bas) in enumerate(bulunanlar):
        icerik_son = bulunanlar[i + 1][1] if i + 1 < len(bulunanlar) else len(tam_metin)
        icerik = tam_metin[icerik_bas:icerik_son].strip()

        if anahtar == "saklanmasi":
            bitis = re.search(
                r"(?:^|\n)\s*(?:ruhsat\s+sahibi|[üu]retim\s+yeri|bu\s+kullanma\s+talimat[ıi].{0,50}onaylanm[ıi][şs]t[ıi]r)",
                icerik,
                flags=re.IGNORECASE,
            )
            if bitis:
                icerik = icerik[: bitis.start()].strip()

        if anahtar == "dikkat_edilmesi_gerekenler":
            etk = ETKILESIM_BASLIK_RE.search(icerik)
            if etk:
                ana_kisim = icerik[: etk.start()].strip()
                etk_kisim = icerik[etk.start() :].strip()
                if len(ana_kisim) >= 40:
                    bolumler[anahtar] = ana_kisim
                if len(etk_kisim) >= 40:
                    bolumler["ilac_etkilesimleri"] = etk_kisim
                continue

        if len(icerik) >= 40:
            bolumler[anahtar] = icerik

    return bolumler


def metni_parcala(metin: str, max_len: int = 750) -> list[str]:
    temiz = re.sub(r"\s+", " ", metin).strip()
    if not temiz:
        return []
    cumleler = [c.strip() for c in re.split(r"(?<=[.!?])\s+", temiz) if c.strip()]

    parcalar = []
    tampon = []
    uzunluk = 0

    for cumle in cumleler:
        if len(cumle) > max_len + 200:
            if tampon:
                parcalar.append(" ".join(tampon))
                tampon, uzunluk = [], 0
            alt, alt_len = [], 0
            for k in cumle.split():
                if alt_len + len(k) + 1 > max_len and alt:
                    parcalar.append(" ".join(alt))
                    alt = [k]
                    alt_len = len(k)
                else:
                    alt.append(k)
                    alt_len += len(k) + 1
            if alt:
                parcalar.append(" ".join(alt))
            continue

        if uzunluk + len(cumle) + 1 > max_len and tampon:
            parcalar.append(" ".join(tampon))
            son = tampon[-1]
            tampon = [son] if len(son) <= 180 else []
            uzunluk = len(tampon[0]) if tampon else 0

        tampon.append(cumle)
        uzunluk += len(cumle) + 1

    if tampon:
        parcalar.append(" ".join(tampon))
    return parcalar


def ayirt_edici_ek_bul(ad: str, tam_adi: str) -> str:
    ad_norm = slugify(ad)
    tam_kelimeler = (tam_adi or "").split()
    ad_kelime_sayisi = len((ad or "").split())
    if ad_kelime_sayisi and len(tam_kelimeler) > ad_kelime_sayisi:
        bas_norm = slugify(" ".join(tam_kelimeler[:ad_kelime_sayisi]))
        if bas_norm == ad_norm:
            ilk = re.sub(r"[^a-zA-ZçğıöşüÇĞİÖŞÜ0-9\-]", "", tam_kelimeler[ad_kelime_sayisi])
            if ilk and tr_lower(ilk) in AYIRT_EDICI_EKLER:
                return ilac_yazi_duzelt(tr_title(ilk))
    return ""


def benzersiz_adlar_ata(kayitlar: list[dict]) -> list[dict]:
    sayac = Counter(tr_lower(ilac_yazi_duzelt(str(k.get("ilac_adi") or ""))) for k in kayitlar)
    kullanilan = set()
    sonuc = []

    for k in kayitlar:
        ad = ilac_yazi_duzelt(str(k.get("ilac_adi") or "").strip()) or "Bilinmeyen İlaç"
        etken_temiz = ilac_yazi_duzelt(str(k.get("etken_madde") or "").strip())
        if sayac[tr_lower(ad)] > 1:
            ek = ayirt_edici_ek_bul(ad, str(k.get("tam_adi") or ""))
            aday = f"{ad} {ek}" if ek else ad
            if not ek or tr_lower(aday) in kullanilan:
                etken_ozet = re.sub(r"\s+", " ", etken_temiz).strip()
                if len(etken_ozet) > 40:
                    etken_ozet = etken_ozet[:37].rstrip(" ,;+/") + "..."
                aday = f"{ad} ({etken_ozet})" if etken_ozet and etken_ozet != "belirtilmemiş" else ad
            ad = aday

        if tr_lower(ad) in kullanilan:
            kisa_hash = hashlib.md5(str(k.get("dosya") or "").encode("utf-8")).hexdigest()[:4]
            ad = f"{ad} #{kisa_hash}"

        kullanilan.add(tr_lower(ad))
        yeni = dict(k)
        yeni["ilac_adi"] = ilac_yazi_duzelt(ad)
        if etken_temiz:
            yeni["etken_madde"] = etken_temiz
        sonuc.append(yeni)

    return sonuc


def pdf_oku(pdf_path: Path) -> str:
    with fitz.open(str(pdf_path)) as doc:
        sayfalar = [page.get_text("text") for page in doc]
    return metin_temizle("\n\n".join(sayfalar))


def main():
    if not MANIFEST_PATH.exists():
        print(f"Manifest bulunamadı: {MANIFEST_PATH}")
        return

    ham_liste = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    gorulen_key = set()
    tekil_liste = []
    for item in ham_liste:
        anahtar = str(item.get("etken_key") or item.get("dosya") or "")
        if not anahtar or anahtar in gorulen_key:
            continue
        gorulen_key.add(anahtar)
        tekil_liste.append(item)

    kayitlar = benzersiz_adlar_ata(tekil_liste)
    print(f"Manifest kayıt: {len(ham_liste)} | Tekilleştirilmiş hedef: {len(kayitlar)}", flush=True)

    islenenler = []
    atlananlar = []
    ids, docs, metas = [], [], []
    gorulen_idler = set()

    for item in tqdm(kayitlar, desc="PDF Ayrıştırılıyor"):
        dosya_adi = str(item.get("dosya") or "")
        pdf_path = RAW_DIR / dosya_adi
        if not dosya_adi or not pdf_path.exists():
            atlananlar.append(f"{item.get('ilac_adi')} | dosya_bulunamadi:{dosya_adi}")
            continue

        try:
            tam_metin = pdf_oku(pdf_path)
            if len(tam_metin) < 300:
                atlananlar.append(f"{item['ilac_adi']} | yetersiz_metin")
                continue

            alt_bas = tr_lower(tam_metin[:1800])
            kub_var = bool(re.search(r"k[ıi]sa\s+[üu]r[üu]n\s+b[ıi]lg[ıi]s[ıi]", alt_bas))
            kt_var = bool(re.search(r"kullanma\s+tal[ıi]mat", alt_bas))
            if kub_var and not kt_var:
                atlananlar.append(f"{item['ilac_adi']} | kub_dosyasi")
                continue

            bolumler = bolumlere_ayir(tam_metin)
            if not bolumler:
                atlananlar.append(f"{item['ilac_adi']} | bolum_ayristirilamadi")
                continue

            ilac_adi = str(item["ilac_adi"])
            tam_adi = str(item.get("tam_adi") or ilac_adi)
            etken_madde = str(item.get("etken_madde") or "belirtilmemiş")
            etken_key = str(item.get("etken_key") or "")
            firma = str(item.get("firma") or "")
            onay_tarihi_kt = str(item.get("onay_tarihi_kt") or "")
            kt_url = str(item.get("kt_url") or "")

            islenenler.append({
                "ilac_adi": ilac_adi,
                "tam_adi": tam_adi,
                "etken_madde": etken_madde,
                "etken_key": etken_key,
                "firma": firma,
                "onay_tarihi_kt": onay_tarihi_kt,
                "kt_url": kt_url,
                "dosya": dosya_adi,
                "bolumler": bolumler,
            })

            kimlik_hash = hashlib.md5(f"{etken_key}|{dosya_adi}".encode("utf-8")).hexdigest()[:8]
            ilac_slug = slugify(ilac_adi)[:35]

            for bolum, metin in bolumler.items():
                for idx, parca in enumerate(metni_parcala(metin)):
                    doc_id = f"{ilac_slug}_{kimlik_hash}_{bolum}_{idx}"
                    if doc_id in gorulen_idler:
                        doc_id = f"{doc_id}_{len(ids)}"
                    gorulen_idler.add(doc_id)
                    ids.append(doc_id)
                    docs.append(f"{ilac_adi} ({etken_madde}) - {bolum}\n{parca}")
                    metas.append({
                        "ilac_adi": ilac_adi,
                        "tam_adi": tam_adi,
                        "etken_madde": etken_madde,
                        "etken_key": etken_key,
                        "firma": firma,
                        "onay_tarihi_kt": onay_tarihi_kt,
                        "kt_url": kt_url,
                        "bolum": bolum,
                        "dosya": dosya_adi,
                    })
        except Exception as e:
            atlananlar.append(f"{item.get('ilac_adi')} | hata:{e}")

    if not ids:
        print("İşlenebilir hiç PDF bulunamadı; mevcut ChromaDB değiştirilmedi.")
        if atlananlar:
            SKIPPED_LOG.write_text("\n".join(atlananlar), encoding="utf-8")
        return

    PROCESSED_JSON.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED_JSON.write_text(
        json.dumps(islenenler, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if atlananlar:
        SKIPPED_LOG.write_text("\n".join(atlananlar), encoding="utf-8")
    elif SKIPPED_LOG.exists():
        SKIPPED_LOG.unlink()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nChromaDB yeniden oluşturuluyor ({len(ids)} parça, cihaz={device}, batch={BATCH_SIZE})...", flush=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embed_fn = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL, device=device)

    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

    for i in tqdm(range(0, len(ids), BATCH_SIZE), desc="ChromaDB Yükleniyor"):
        collection.add(
            ids=ids[i : i + BATCH_SIZE],
            documents=docs[i : i + BATCH_SIZE],
            metadatas=metas[i : i + BATCH_SIZE],
        )

    mevcut_adlar = [tr_lower(x["ilac_adi"]) for x in islenenler]
    eksik_13 = [m for m in CEKIRDEK_13 if not any(m in ad for ad in mevcut_adlar)]
    etkilesim_bolumlu = sum(1 for x in islenenler if "ilac_etkilesimleri" in x["bolumler"])

    print("\n--- ÖZET ---")
    print(f"Cihaz                     : {device}")
    print(f"İşlenen İlaç (PDF)        : {len(islenenler)}")
    print(f"Atlanan PDF               : {len(atlananlar)}")
    print(f"Etkileşim bölümü ayrılan  : {etkilesim_bolumlu} / {len(islenenler)}")
    print(f"ChromaDB Toplam Parça     : {collection.count()}")
    print(f"Eksik çekirdek ilaç (13)  : {eksik_13 if eksik_13 else 'Yok (13/13 tamam)'}")
    print("\nİlk 10 kayıt:")
    for kayit in islenenler[:10]:
        print(f"  - {kayit['ilac_adi']} — {kayit['etken_madde']}")
    if atlananlar:
        print(f"\nAtlanan detayları: {SKIPPED_LOG}")


if __name__ == "__main__":
    main()