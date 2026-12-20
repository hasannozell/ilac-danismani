import re
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

import requests
try:
    import pymupdf as fitz
except ImportError:
    import fitz

BASE_DIR = Path(__file__).resolve().parent.parent
LINKS_FILE = BASE_DIR / "data" / "kt_linkler.txt"
OUT_DIR = BASE_DIR / "data" / "raw_pdfs"
FAILED_LOG = BASE_DIR / "data" / "failed_downloads.txt"
SKIPPED_KUB = BASE_DIR / "data" / "skipped_kub.txt"

OUT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}
TR_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def slugify(text: str) -> str:
    text = text.translate(TR_ASCII).lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text or "ilac"


def dosya_adi_uret(satir: str, idx: int) -> tuple[str, str]:
    if "|" in satir:
        ad, url = satir.split("|", 1)
        return f"{slugify(ad.strip())}.pdf", url.strip()
    url = satir.strip()
    yol = unquote(urlparse(url).path)
    ham_ad = Path(yol).stem
    return f"{slugify(ham_ad) if ham_ad else f'ilac_{idx}'}.pdf", url


def pdf_indir(url: str, deneme: int = 3) -> bytes:
    son_hata = None
    for i in range(deneme):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            r.raise_for_status()
            return r.content
        except requests.RequestException as e:
            son_hata = e
            time.sleep(2 * (i + 1))
    raise son_hata


def kt_kontrol(pdf_bytes: bytes) -> tuple[bool, str]:
    if not pdf_bytes.startswith(b"%PDF"):
        return False, "gecersiz_pdf_basligi"
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        if doc.page_count == 0:
            return False, "bos_pdf"
        ilk_metin = doc[0].get_text().lower()
        doc.close()
        if "kısa ürün bilgisi" in ilk_metin and "kullanma talimatı" not in ilk_metin:
            return False, "kub_dosyasi"
        return True, "ok"
    except Exception as e:
        return False, f"okuma_hatasi:{e}"


def main():
    if not LINKS_FILE.exists():
        print(f"Dosya bulunamadı: {LINKS_FILE}")
        return

    satirlar = [
        s.strip() for s in LINKS_FILE.read_text(encoding="utf-8").splitlines()
        if s.strip() and not s.strip().startswith("#")
    ]
    satirlar = list(dict.fromkeys(satirlar))

    indirilen = atlanan = kub_atlanan = basarisiz = 0
    hatalar, kubler = [], []

    for idx, satir in enumerate(satirlar, start=1):
        dosya_adi, url = dosya_adi_uret(satir, idx)
        hedef = OUT_DIR / dosya_adi

        if hedef.exists():
            atlanan += 1
            print(f"[{idx}/{len(satirlar)}] Atlandı (var): {dosya_adi}")
            continue

        try:
            veri = pdf_indir(url)
            uygun, durum = kt_kontrol(veri)
            if durum == "kub_dosyasi":
                kub_atlanan += 1
                kubler.append(f"{dosya_adi} | {url}")
                print(f"[{idx}/{len(satirlar)}] KÜB atlandı: {dosya_adi}")
                continue
            if not uygun:
                raise ValueError(durum)

            hedef.write_bytes(veri)
            indirilen += 1
            print(f"[{idx}/{len(satirlar)}] İndirildi: {dosya_adi}")
        except Exception as e:
            basarisiz += 1
            hatalar.append(f"{url} | {e}")
            print(f"[{idx}/{len(satirlar)}] HATA: {dosya_adi} -> {e}")

        time.sleep(2)

    if hatalar:
        FAILED_LOG.write_text("\n".join(hatalar), encoding="utf-8")
    if kubler:
        SKIPPED_KUB.write_text("\n".join(kubler), encoding="utf-8")

    print(
        f"\nÖzet -> İndirildi: {indirilen} | Mevcut: {atlanan} | "
        f"KÜB atlandı: {kub_atlanan} | Başarısız: {basarisiz}"
    )


if __name__ == "__main__":
    main()
