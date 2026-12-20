import argparse
import hashlib
import html
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote, urljoin

import requests

try:
    import pymupdf as fitz
except ImportError:
    import fitz

BASE_URL = "https://www.titck.gov.tr"
PAGE_URL = f"{BASE_URL}/kubkt"
API_URL = f"{BASE_URL}/getkubktviewdatatable"

BASE_DIR = Path(__file__).resolve().parent.parent
CATALOG_PATH = BASE_DIR / "data" / "titck_catalog.json"
OUT_DIR = BASE_DIR / "data" / "raw_pdfs_titck"
MANIFEST_PATH = OUT_DIR / "manifest.json"
FAILED_LOG = OUT_DIR / "failed_downloads.txt"

HEADERS_PAGE = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
}

COLUMNS = [
    ("name", True),
    ("element", True),
    ("firmName", True),
    ("confirmationDateKub", True),
    ("confirmationDateKt", True),
    ("documentPathKub", False),
    ("documentPathKt", False),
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

FORM_KELIMELERI = {
    "film", "kapli", "enterik", "tablet", "tb", "kapsul", "yumusak", "sert",
    "efervesan", "cigneme", "agizda", "dagilan", "uzatilmis", "salimli",
    "degistirilmis", "surup", "suspansiyon", "cozelti", "solusyon", "damla",
    "sprey", "krem", "jel", "merhem", "pomad", "losyon", "ampul", "flakon",
    "enjektabl", "enjeksiyon", "enjeksiyonluk", "infuzyon", "inhalasyon",
    "inhaler", "nebul", "toz", "sase", "granul", "supozituvar", "ovul",
    "draje", "pastil", "gargara", "mikropellet", "pediatrik", "oral",
    "nazal", "oftalmik", "iv", "im", "sr", "xr", "cr", "mr", "er", "od", "lp",
}

DISLANAN_URUN_KELIMELERI = (
    "asi ", "asi,", "toksoid", "inaktif ", "konjuge", "immunoglobulin",
    "serum ", "diyaliz", "radyofarmasotik", "kontrast", "konsantre",
    "infuzyon", "enjektor", "enjeksiyon", "flakon", "liyofilize",
    "parenteral", "anestezik", "kemoterapi", "hemodiyaliz", "irrigasyon",
)

ORAL_TERCIH_KELIMELERI = ("tablet", "kapsul", "film", "sase", "surup", "suspansiyon", "draje", "efervesan")

ONCELIKLI_MARKALAR = [
    "parol", "apranax", "arveles", "augmentin", "beloc", "coraspin", "dolorex",
    "katarin", "lansor", "majezik", "nexium", "nurofen", "ventolin",
    "novalgin", "etol", "melox", "buscopan", "muscoril", "parafon", "contramal",
    "largopen", "klacid", "azitro", "zinnat", "cipro", "avelox", "flagyl",
    "biteral", "monurol", "bactrim", "triflucan", "monodoks", "tavanic",
    "pantpas", "famodin", "gaviscon", "rennie", "talcid", "metpamid", "motilium",
    "debridat", "duphalac", "reflor", "zofran", "tylol hot", "theraflu", "asist",
    "levopront", "otrivine", "zyrtec", "aerius", "xyzal", "avil", "singulair",
    "symbicort", "atarax", "norvasc", "delix", "concor", "lasix", "plavix",
    "coumadin", "xarelto", "eliquis", "lipitor", "crestor", "glucophage",
    "diamicron", "januvia", "jardiance", "euthyrox", "prednol", "cipralex",
    "lustral", "prozac", "efexor", "lyrica", "neurontin", "betaserc",
    "dramamine", "dideral", "aspirin", "suprax", "forxiga", "coversyl",
    "ursofalk", "colchicum", "tegretol", "keppra", "imigran", "telfast",
]

ONCELIKLI_ETKENLER = [
    "parasetamol", "naproksen", "asetilsalisilik asit", "deksketoprofen",
    "diklofenak", "flurbiprofen", "ibuprofen", "etodolak", "meloksikam",
    "metamizol", "nimesulid", "tiyokolsikosid", "hiyosin", "tramadol",
    "klorzoksazon", "amoksisilin", "klavulanik", "klaritromisin", "azitromisin",
    "sefuroksim", "sefiksim", "sefdinir", "siprofloksasin", "levofloksasin",
    "moksifloksasin", "metronidazol", "ornidazol", "doksisiklin", "fosfomisin",
    "flukonazol", "asiklovir", "valasiklovir", "sulfametoksazol",
    "pantoprazol", "lansoprazol", "esomeprazol", "omeprazol", "rabeprazol",
    "famotidin", "metoklopramid", "domperidon", "trimebutin", "laktuloz",
    "ondansetron", "mebeverin", "salbutamol", "budesonid", "montelukast",
    "asetilsistein", "levodropropizin", "setirizin", "desloratadin",
    "levosetirizin", "bilastin", "feksofenadin", "hidroksizin", "feniramin",
    "ksilometazolin", "oksolamin", "metoprolol", "bisoprolol", "propranolol",
    "nebivolol", "karvedilol", "amlodipin", "ramipril", "perindopril",
    "valsartan", "losartan", "kandesartan", "telmisartan", "furosemid",
    "hidroklorotiyazid", "spironolakton", "klopidogrel", "varfarin",
    "rivaroksaban", "apiksaban", "edoksaban", "dabigatran", "atorvastatin",
    "rosuvastatin", "simvastatin", "fenofibrat", "metformin", "gliklazid",
    "glimepirid", "sitagliptin", "vildagliptin", "empagliflozin",
    "dapagliflozin", "levotiroksin", "metimazol", "propiltiyourasil",
    "metilprednizolon", "prednizolon", "deksametazon", "essitalopram",
    "sertralin", "fluoksetin", "paroksetin", "sitalopram", "venlafaksin",
    "duloksetin", "mirtazapin", "trazodon", "ketiapin", "alprazolam",
    "pregabalin", "gabapentin", "levetirasetam", "karbamazepin", "valproat",
    "lamotrijin", "betahistin", "dimenhidrinat", "flunarizin", "sumatriptan",
    "allopurinol", "kolsisin", "tamsulosin", "finasterid", "sildenafil",
    "tadalafil", "kolekalsiferol", "folik asit", "alendronat", "ursodeoksikolik",
    "izotretinoin",
]


def tr_lower(text: str) -> str:
    return (text or "").translate(TR_LOWER_MAP).replace("\u0307", "")


def tr_title(text: str) -> str:
    sonuc = []
    for kelime in (text or "").split():
        alt = tr_lower(kelime)
        if not alt:
            continue
        sonuc.append(alt[0].translate(TR_UPPER_MAP) + alt[1:])
    return " ".join(sonuc)


def norm_ascii(text: str) -> str:
    s = tr_lower(text).translate(TR_ASCII)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", tr_lower(text).translate(TR_ASCII)).strip("_") or "ilac"


def etken_key(etken: str) -> str:
    parcalar = re.split(r"[,;+/\n]|\bve\b", tr_lower(etken or ""))
    temizler = sorted({slugify(p) for p in parcalar if slugify(p) and slugify(p) != "ilac"})
    return "+".join(temizler)


def etken_temizle(etken: str) -> str:
    s = re.sub(r"<[^>]+>", " ", html.unescape(str(etken or "")))
    s = re.sub(r"\s+", " ", s).strip(" .,;:-")
    return tr_lower(s) if s else "belirtilmemiş"


def kisa_marka_adi(tam_adi: str) -> str:
    parcalar = []
    for kelime in (tam_adi or "").split():
        temiz_k = norm_ascii(kelime)
        if not temiz_k:
            continue
        if re.search(r"\d", temiz_k) or temiz_k in FORM_KELIMELERI:
            if parcalar:
                break
            continue
        parcalar.append(kelime.strip(",.;:-"))
        if len(parcalar) == 2:
            break
    if parcalar:
        return tr_title(" ".join(parcalar))
    return tr_title(re.sub(r"\s+", " ", (tam_adi or "")[:40]).strip()) or "Bilinmeyen İlaç"


def kt_url_coz(raw_val) -> str | None:
    if raw_val is None:
        return None
    s = html.unescape(str(raw_val)).strip()
    if not s or s.lower() in {"null", "none", "-", "yok"}:
        return None
    href_match = re.search(r'href=["\']([^"\']+)["\']', s, flags=re.IGNORECASE)
    if href_match:
        s = href_match.group(1).strip()
    if s.startswith("http://") or s.startswith("https://"):
        return s
    if s.startswith("/"):
        return f"{BASE_URL}{s}"
    if s.lower().startswith("storage/"):
        return f"{BASE_URL}/{s}"
    if s.lower().startswith("archive/"):
        return f"{BASE_URL}/storage/{s}"
    return urljoin(f"{BASE_URL}/", s)


def tarih_anahtari(tarih_str: str) -> tuple[int, int, int]:
    s = str(tarih_str or "").strip()
    m = re.match(r"^(\d{1,2})[./\-](\d{1,2})[./\-](\d{4})$", s)
    if m:
        return (int(m.group(3)), int(m.group(2)), int(m.group(1)))
    m = re.match(r"^(\d{4})[./\-](\d{1,2})[./\-](\d{1,2})", s)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    return (0, 0, 0)


def session_baslat() -> tuple[requests.Session, str]:
    session = requests.Session()
    session.headers.update(HEADERS_PAGE)
    r = session.get(PAGE_URL, timeout=30)
    r.raise_for_status()
    page_html = r.text

    desenler = [
        r'<meta[^>]+name=["\']csrf-token["\'][^>]+content=["\']([^"\']+)["\']',
        r'name=["\']_token["\'][^>]+value=["\']([^"\']+)["\']',
        r'(?<![A-Za-z0-9_])["\']?_token["\']?\s*[:=]\s*["\']([A-Za-z0-9_\-]{20,})["\']',
    ]
    token = ""
    for d in desenler:
        m = re.search(d, page_html, flags=re.IGNORECASE)
        if m:
            token = m.group(1)
            break

    if not token:
        raise RuntimeError("Sayfa HTML'inde CSRF _token bulunamadı; /kubkt erişimini kontrol et.")

    return session, token


def post_headers(session: requests.Session, token: str) -> dict:
    h = {
        "Accept": "application/json, text/javascript, */*; q=0.01",
        "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
        "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
        "Origin": BASE_URL,
        "Referer": PAGE_URL,
        "X-Requested-With": "XMLHttpRequest",
        "X-CSRF-TOKEN": token,
    }
    xsrf = session.cookies.get("XSRF-TOKEN")
    if xsrf:
        h["X-XSRF-TOKEN"] = unquote(xsrf)
    return h


def datatables_payload(draw: int, start: int, length: int, token: str) -> dict:
    payload = {"draw": str(draw)}
    for idx, (col_name, orderable) in enumerate(COLUMNS):
        payload[f"columns[{idx}][data]"] = col_name
        payload[f"columns[{idx}][name]"] = ""
        payload[f"columns[{idx}][searchable]"] = "true"
        payload[f"columns[{idx}][orderable]"] = "true" if orderable else "false"
        payload[f"columns[{idx}][search][value]"] = ""
        payload[f"columns[{idx}][search][regex]"] = "false"
    payload.update({
        "order[0][column]": "4",
        "order[0][dir]": "desc",
        "start": str(start),
        "length": str(length),
        "search[value]": "",
        "search[regex]": "false",
        "_token": token,
    })
    return payload


def katalog_cek(delay: float = 0.8):
    print("TİTCK oturumu ve CSRF token alınıyor...")
    session, token = session_baslat()

    page_size = 500
    start = 0
    draw = 1
    records_total = None
    tum_satirlar = []
    ilk_ornek_yazildi = False

    while True:
        veri = None
        for deneme in range(3):
            try:
                r = session.post(
                    API_URL,
                    data=datatables_payload(draw, start, page_size, token),
                    headers=post_headers(session, token),
                    timeout=45,
                )
                if r.status_code == 419:
                    print("CSRF süresi doldu, oturum yenileniyor...")
                    session, token = session_baslat()
                    continue
                if r.status_code >= 500 and page_size > 100:
                    page_size = 100
                    print(f"Sunucu {r.status_code} döndü, sayfa boyutu {page_size} yapıldı.")
                    continue
                if r.status_code >= 500 and page_size > 50:
                    page_size = 50
                    print(f"Sunucu {r.status_code} döndü, sayfa boyutu {page_size} yapıldı.")
                    continue
                r.raise_for_status()
                veri = r.json()
                break
            except Exception as e:
                if start == 0 and page_size > 100:
                    page_size = 100
                    print(f"İlk istek hatası ({e}), sayfa boyutu {page_size} ile deneniyor...")
                    time.sleep(1.5)
                    continue
                print(f"İstek hatası (start={start}, deneme={deneme + 1}): {e}")
                time.sleep(2.5 * (deneme + 1))

        if veri is None:
            raise RuntimeError(f"Katalog çekimi durduruldu (start={start}).")

        satirlar = veri.get("data") or []
        if records_total is None:
            records_total = int(veri.get("recordsTotal") or 0)
            print(f"Toplam kayıt: {records_total} | sayfa boyutu: {page_size}")

        if not satirlar:
            break

        if not ilk_ornek_yazildi:
            ornek = satirlar[0]
            print("Örnek ham documentPathKt:", repr(ornek.get("documentPathKt")))
            print("Çözülmüş KT URL         :", kt_url_coz(ornek.get("documentPathKt")))
            ilk_ornek_yazildi = True

        for row in satirlar:
            tam_ad = re.sub(r"<[^>]+>", " ", html.unescape(str(row.get("name") or ""))).strip()
            tam_ad = re.sub(r"\s+", " ", tam_ad)
            etken_ham = re.sub(r"<[^>]+>", " ", html.unescape(str(row.get("element") or ""))).strip()
            etken_temiz = etken_temizle(etken_ham)
            firma = re.sub(r"<[^>]+>", " ", html.unescape(str(row.get("firmName") or ""))).strip()
            kt_tarih = str(row.get("confirmationDateKt") or "").strip()
            kub_tarih = str(row.get("confirmationDateKub") or "").strip()
            kt_url = kt_url_coz(row.get("documentPathKt"))

            tum_satirlar.append({
                "ilac_adi": kisa_marka_adi(tam_ad),
                "tam_adi": tam_ad,
                "etken_madde": etken_temiz,
                "etken_key": etken_key(etken_ham),
                "firma": firma,
                "onay_tarihi_kt": kt_tarih,
                "onay_tarihi_kub": kub_tarih,
                "kt_url": kt_url,
            })

        start += len(satirlar)
        draw += 1
        print(f"İlerleme: {start} / {records_total} satır çekildi", end="\r", flush=True)

        if records_total and start >= records_total:
            break
        time.sleep(delay)

    print()
    CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CATALOG_PATH.write_text(json.dumps(tum_satirlar, ensure_ascii=False, indent=2), encoding="utf-8")

    kt_var = sum(1 for x in tum_satirlar if x.get("kt_url"))
    benzersiz_etken = {x["etken_key"] for x in tum_satirlar if x.get("etken_key") and x.get("kt_url")}
    sayac = Counter(
        x["etken_key"] for x in tum_satirlar
        if x.get("etken_key") and x.get("kt_url") and not dislanan_urun_mu(x["tam_adi"], x["etken_madde"])
    )

    print(f"Katalog kaydedildi       : {CATALOG_PATH}")
    print(f"Toplam satır             : {len(tum_satirlar)}")
    print(f"KT linki olan satır      : {kt_var}")
    print(f"Benzersiz etken madde    : {len(benzersiz_etken)}")
    print("\nEn fazla ürünü olan ilk 15 etken madde:")
    for anahtar, adet in sayac.most_common(15):
        print(f"  - {anahtar}: {adet} kayıt")


def dislanan_urun_mu(tam_adi: str, etken_madde: str) -> bool:
    birlesik = f" {norm_ascii(tam_adi)} {norm_ascii(etken_madde)} "
    return any(k in birlesik for k in DISLANAN_URUN_KELIMELERI)


def marka_oncelikli_mi(tam_adi: str) -> tuple[bool, str]:
    norm_ad = norm_ascii(tam_adi)
    for marka in ONCELIKLI_MARKALAR:
        if re.search(rf"\b{re.escape(marka)}\b", norm_ad):
            return True, marka
    return False, ""


def etken_oncelikli_mi(etken_madde: str) -> bool:
    norm_et = norm_ascii(etken_madde)
    return any(re.search(rf"\b{re.escape(e)}\b", norm_et) for e in ONCELIKLI_ETKENLER)


def satir_skoru(row: dict) -> tuple:
    norm_ad = norm_ascii(row["tam_adi"])
    marka_hit, marka = marka_oncelikli_mi(row["tam_adi"])
    puan = 0
    if marka_hit:
        puan += 1000
        if norm_ad.startswith(marka + " ") or norm_ad == marka:
            puan += 100
    if any(k in norm_ad for k in ORAL_TERCIH_KELIMELERI):
        puan += 50
    if "tablet" in norm_ad or "kapsul" in norm_ad:
        puan += 20
    if "pediatrik" in norm_ad or "bebek" in norm_ad or "cocuk" in norm_ad:
        puan -= 15
    if dislanan_urun_mu(row["tam_adi"], row["etken_madde"]):
        puan -= 500
    return (puan, tarih_anahtari(row.get("onay_tarihi_kt", "")))


def hedef_sec(katalog: list[dict], limit: int) -> list[dict]:
    gruplar = defaultdict(list)
    for row in katalog:
        if not row.get("kt_url") or not row.get("etken_key"):
            continue
        gruplar[row["etken_key"]].append(row)

    aday_gruplar = []
    for key, satirlar in gruplar.items():
        en_iyi = max(satirlar, key=satir_skoru)
        marka_hit, _ = marka_oncelikli_mi(en_iyi["tam_adi"])
        etken_hit = etken_oncelikli_mi(en_iyi["etken_madde"])
        dislandi = dislanan_urun_mu(en_iyi["tam_adi"], en_iyi["etken_madde"])
        if dislandi and not marka_hit:
            continue

        oral_sayisi = sum(
            1 for r in satirlar
            if any(k in norm_ascii(r["tam_adi"]) for k in ORAL_TERCIH_KELIMELERI)
            and not dislanan_urun_mu(r["tam_adi"], r["etken_madde"])
        )
        # 1: Öncelikli marka, 2: Öncelikli etken madde, 3: Katalogdaki yaygınlık (oral ürün sayısı)
        if marka_hit:
            oncelik_sinifi = 3
        elif etken_hit:
            oncelik_sinifi = 2
        else:
            oncelik_sinifi = 1

        aday_gruplar.append((
            oncelik_sinifi,
            oral_sayisi,
            len(satirlar),
            tarih_anahtari(en_iyi.get("onay_tarihi_kt", "")),
            en_iyi,
        ))

    aday_gruplar.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
    return [x[4] for x in aday_gruplar[:limit]]


def pdf_dogrula(pdf_bytes: bytes) -> tuple[bool, str]:
    if not pdf_bytes.startswith(b"%PDF"):
        return False, "gecersiz_pdf_basligi"
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            if doc.page_count == 0:
                return False, "bos_pdf"
            ilk_metin = tr_lower("\n".join(doc[i].get_text("text") for i in range(min(2, doc.page_count))))
        if len(ilk_metin.strip()) < 150:
            return False, "yetersiz_metin"
        if "kısa ürün bilgisi" in ilk_metin and "kullanma talimat" not in ilk_metin:
            return False, "kub_dosyasi"
        return True, "ok"
    except Exception as e:
        return False, f"okuma_hatasi:{e}"


def pdf_indir_toplu(limit: int, delay: float = 1.0):
    if not CATALOG_PATH.exists():
        raise FileNotFoundError(f"Önce katalog çekilmeli: python scripts/fetch_titck_kt.py --catalog")

    katalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    hedefler = hedef_sec(katalog, limit)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {}
    if MANIFEST_PATH.exists():
        eski_liste = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        manifest = {x["dosya"]: x for x in eski_liste}

    session = requests.Session()
    session.headers.update({
        "User-Agent": HEADERS_PAGE["User-Agent"],
        "Referer": PAGE_URL,
    })

    indirilen = mevcut = basarisiz = 0
    hatalar = []

    print(f"Hedeflenen tekilleştirilmiş KT sayısı: {len(hedefler)}")
    try:
        for idx, row in enumerate(hedefler, start=1):
            key_hash = hashlib.md5(row["etken_key"].encode("utf-8")).hexdigest()[:6]
            dosya_adi = f"{slugify(row['ilac_adi'])[:35]}_{key_hash}.pdf"
            hedef_yol = OUT_DIR / dosya_adi

            if hedef_yol.exists() and hedef_yol.stat().st_size > 1000:
                if dosya_adi not in manifest:
                    manifest[dosya_adi] = {**row, "dosya": dosya_adi}
                mevcut += 1
                print(f"[{idx}/{len(hedefler)}] Mevcut: {row['ilac_adi']} ({row['etken_madde']})")
                continue

            basarili = False
            son_hata = ""
            for deneme in range(3):
                try:
                    r = session.get(row["kt_url"], timeout=35, allow_redirects=True)
                    r.raise_for_status()
                    uygun, durum = pdf_dogrula(r.content)
                    if not uygun:
                        son_hata = durum
                        break
                    hedef_yol.write_bytes(r.content)
                    manifest[dosya_adi] = {**row, "dosya": dosya_adi}
                    indirilen += 1
                    basarili = True
                    print(f"[{idx}/{len(hedefler)}] İndirildi: {row['ilac_adi']} — {row['etken_madde'][:45]}")
                    break
                except Exception as e:
                    son_hata = str(e)
                    time.sleep(2 * (deneme + 1))

            if not basarili:
                basarisiz += 1
                hatalar.append(f"{row['ilac_adi']} | {row['kt_url']} | {son_hata}")
                print(f"[{idx}/{len(hedefler)}] HATA: {row['ilac_adi']} -> {son_hata}")

            if indirilen > 0 and indirilen % 10 == 0:
                MANIFEST_PATH.write_text(
                    json.dumps(list(manifest.values()), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            time.sleep(delay)
    except KeyboardInterrupt:
        print("\nKullanıcı tarafından durduruldu; şimdiye kadar inenler kaydediliyor...")
    finally:
        MANIFEST_PATH.write_text(
            json.dumps(list(manifest.values()), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if hatalar:
            FAILED_LOG.write_text("\n".join(hatalar), encoding="utf-8")

    print(
        f"\nÖzet -> İndirildi: {indirilen} | Mevcut: {mevcut} | "
        f"Başarısız: {basarisiz} | Manifest toplam: {len(manifest)}"
    )
    if hatalar:
        print(f"Hata logu: {FAILED_LOG}")


def main():
    parser = argparse.ArgumentParser(description="TİTCK Katalog ve Tekilleştirilmiş KT İndirici")
    parser.add_argument("--catalog", action="store_true", help="Tüm 15.973 satırlık katalog JSON dosyasını indir")
    parser.add_argument("--download", action="store_true", help="Öncelikli ve yaygın KT PDF'lerini indir")
    parser.add_argument("--limit", type=int, default=400, help="İndirilecek maksimum benzersiz KT sayısı")
    parser.add_argument("--delay", type=float, default=1.0, help="İstekler arası bekleme süresi (saniye)")
    args = parser.parse_args()

    if not args.catalog and not args.download:
        parser.print_help()
        return

    if args.catalog:
        katalog_cek(delay=min(args.delay, 1.0))
    if args.download:
        pdf_indir_toplu(limit=args.limit, delay=args.delay)


if __name__ == "__main__":
    main()
