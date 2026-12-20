"""Tüm ham KT/KÜB PDF'lerini ayrıştırır, JSON çıktısını üretir ve ChromaDB'ye batch halinde indeksler.

Mevcut notebooks/01_pdf_parser.ipynb mantığını korur; ek olarak:
- tqdm ilerleme çubuğu
- ChromaDB'ye batch (varsayılan 250 chunk) ekleme
- Çakışmasız slugify edilmiş ChromaDB ID'leri
- Bozuk veya okunamayan PDF'lerde güvenli hata yakalama
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import pymupdf
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw_pdfs"
OUT_PATH = BASE_DIR / "data" / "processed" / "prospektusler.json"
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = "prospektusler"

TR_TRANS = str.maketrans(
    "ABCÇDEFGĞHIİJKLMNOÖPQRSŞTUÜVWXYZ",
    "abcçdefgğhıijklmnoöpqrsştuüvwxyz",
)

ASCII_TRANS = str.maketrans(
    {
        "ç": "c",
        "ğ": "g",
        "ı": "i",
        "ö": "o",
        "ş": "s",
        "ü": "u",
        "Ç": "c",
        "Ğ": "g",
        "İ": "i",
        "I": "i",
        "Ö": "o",
        "Ş": "s",
        "Ü": "u",
    }
)

# PDF başlığından okunamazsa devreye girecek yedek etken madde sözlüğü
YEDEK_ETKEN_MADDELER = {
    "parol": "parasetamol",
    "apranax": "naproksen sodyum",
    "arveles": "deksketoprofen trometamol",
    "augmentin": "amoksisilin, klavulanik asit",
    "majezik": "flurbiprofen",
    "nexium": "esomeprazol",
    "coraspin": "asetilsalisilik asit",
    "nurofen": "ibuprofen",
    "dolorex": "diklofenak potasyum",
    "lansor": "lansoprazol",
    "katarin": "parasetamol, oksolamin, klorfeniramin",
    "beloc": "metoprolol süksinat",
    "ventolin": "salbutamol",
}

BOLUM_ETIKETLERI = {
    "nedir_ne_icin_kullanilir": "Nedir ve Ne İçin Kullanılır",
    "dikkat_edilmesi_gerekenler": "Dikkat Edilmesi Gerekenler",
    "ilac_etkilesimleri": "Diğer İlaçlarla Etkileşimler",
    "nasil_kullanilir": "Nasıl Kullanılır / Dozaj",
    "olasi_yan_etkiler": "Olası Yan Etkiler",
    "saklanmasi": "Saklama Koşulları",
}


def tr_lower(text: str) -> str:
    return text.translate(TR_TRANS)


def slugify(text: str) -> str:
    """Türkçe karakterleri ve özel işaretleri ASCII küçük harfli güvenli ID'ye dönüştürür."""
    norm = unicodedata.normalize("NFC", text).replace("i\u0307", "i")
    norm = tr_lower(norm).translate(ASCII_TRANS)
    norm = unicodedata.normalize("NFKD", norm).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "_", norm).strip("_")
    return slug or "ilac"


def extract_text_from_pdf(pdf_path: Path) -> str:
    doc = pymupdf.open(pdf_path)
    try:
        pages = [page.get_text("text") for page in doc]
    finally:
        doc.close()
    text = "\n".join(pages)
    # Eski PDF fontlarından kaynaklanan bozuk Türkçe karakterleri düzelt
    text = text.translate(str.maketrans({"Ģ": "ş", "ġ": "Ş", "Ġ": "İ", "Ğ": "Ğ", "ı": "ı"}))
    text = unicodedata.normalize("NFC", text).replace("i\u0307", "i")
    text = re.sub(r"(?m)^\s*\d+\s*/\s*\d+\s*$", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_active_ingredient(text: str, ilac_key: str) -> str:
    m = re.search(r"etkin\s+madde(ler)?\s*:\s*([^\n]{5,180})", tr_lower(text))
    if m:
        satir = m.group(2).strip()
        satir = re.sub(
            r"her\s+(bir\s+|1\s+)?(enterik\s+)?(film\s+)?(kaplı\s+)?(tablet(?:te)?|kapsül(?:de)?|ml|ölçek|saşe)\s*",
            "",
            satir,
        )
        satir = re.sub(r"\b\d+([.,]\d+)?\s*(mg|g|mcg|ml|iu)\b", "", satir)
        satir = re.sub(r"\biçerir\.?$", "", satir).strip(" .,;:-")
        if 3 <= len(satir) <= 100:
            return satir
    return YEDEK_ETKEN_MADDELER.get(ilac_key, "belirtilmemiş")


def slice_by_patterns(body: str, pattern_map: list[tuple[str, str]], take_last: bool = False) -> dict[str, str]:
    norm = tr_lower(body)
    positions = []
    for target_key, pattern in pattern_map:
        matches = list(re.finditer(pattern, norm))
        if matches:
            m = matches[-1] if take_last else matches[0]
            positions.append((m.start(), target_key))

    positions.sort(key=lambda x: x[0])
    sections: dict[str, str] = {}
    for i, (start_idx, target_key) in enumerate(positions):
        if target_key.startswith("_skip"):
            continue
        end_idx = positions[i + 1][0] if i + 1 < len(positions) else len(body)
        chunk = body[start_idx:end_idx].strip()
        if target_key in sections:
            sections[target_key] = sections[target_key] + "\n\n" + chunk
        else:
            sections[target_key] = chunk
    return sections


def parse_document(text: str) -> tuple[str, dict[str, str]]:
    norm = tr_lower(text)
    if re.search(r"kısa\s+ürün\s+bilgisi|4\.1\.?\s+terapötik\s+endikasyonlar", norm):
        patterns = [
            ("nedir_ne_icin_kullanilir", r"(?m)^\s*4\.1\.?\s+terapötik\s+endikasyonlar"),
            ("nasil_kullanilir", r"(?m)^\s*4\.2\.?\s+pozoloji"),
            ("dikkat_edilmesi_gerekenler", r"(?m)^\s*4\.3\.?\s+kontrendikasyonlar"),
            ("dikkat_edilmesi_gerekenler", r"(?m)^\s*4\.4\.?\s+özel\s+kullanım"),
            ("ilac_etkilesimleri", r"(?m)^\s*4\.5\.?\s+diğer\s+tıbbi\s+ürünler"),
            ("dikkat_edilmesi_gerekenler", r"(?m)^\s*4\.6\.?\s+gebelik"),
            ("_skip_47", r"(?m)^\s*4\.7\.?\s+araç"),
            ("olasi_yan_etkiler", r"(?m)^\s*4\.8\.?\s*(istenmeyen|yan)\s+etk"),
            ("_skip_49", r"(?m)^\s*4\.9\.?\s+doz\s+aşımı"),
            ("_skip_5", r"(?m)^\s*5\.?\s+farmakolojik"),
            ("saklanmasi", r"(?m)^\s*6\.4\.?\s+.*saklama"),
            ("_skip_65", r"(?m)^\s*6\.5\.?\s+ambalaj"),
        ]
        return "KUB", slice_by_patterns(text, patterns)

    toc = re.search(r"başlıkları\s+yer\s+almaktadır\.?", norm)
    body = text[toc.end():] if toc else text
    patterns = [
        ("nedir_ne_icin_kullanilir", r"(?m)^\s*1\.\s*[\s\S]{0,120}?nedir\s+ve\s+ne\s+için"),
        ("dikkat_edilmesi_gerekenler", r"(?m)^\s*2\.\s*[\s\S]{0,120}?kullanmadan\s+önce"),
        ("nasil_kullanilir", r"(?m)^\s*3\.\s*[\s\S]{0,120}?nasıl\s+kullanılır"),
        ("olasi_yan_etkiler", r"(?m)^\s*4\.\s*[\s\S]{0,120}?yan\s+etkiler"),
        ("saklanmasi", r"(?m)^\s*5\.\s*[\s\S]{0,120}?saklanması"),
        ("_skip_6", r"(?m)^\s*6\.\s*diğer\s+bilgiler"),
    ]
    kt_sections = slice_by_patterns(body, patterns, take_last=True)
    if kt_sections:
        return "KT", kt_sections

    # Eski prospektüs formatı (örn. ENDİKASYONLARI / KONTRENDİKASYONLARI / UYARILAR) için yedek ayrıştırma
    legacy_patterns = [
        ("nedir_ne_icin_kullanilir", r"(?m)^\s*endikasyonlar[ıi]?\s*:?"),
        ("dikkat_edilmesi_gerekenler", r"(?m)^\s*kontrendikasyonlar[ıi]?\s*:?"),
        ("dikkat_edilmesi_gerekenler", r"(?m)^\s*uyar[ıi]lar\s*/?\s*önlemler\s*:?"),
        ("olasi_yan_etkiler", r"(?m)^\s*yan\s+etkiler(?:\s*/\s*advers\s+etkiler)?\s*:?"),
        ("ilac_etkilesimleri", r"(?m)^\s*ilaç\s+etkileş(?:im|me)leri(?:\s+ve\s+diğer\s+etkileş(?:im|me)ler)?\s*:?"),
        ("nasil_kullanilir", r"(?m)^\s*kullan[ıi]m\s+şekli\s+ve\s+dozu\s*:?"),
        ("_skip_doz_asimi", r"(?m)^\s*doz\s+aş[ıi]m[ıi]"),
        ("saklanmasi", r"(?m)^\s*saklama\s+koşullar[ıi]\s*:?"),
        ("_skip_ticari", r"(?m)^\s*ticari\s+takdim\s+şekli"),
    ]
    legacy_sections = slice_by_patterns(text, legacy_patterns)
    if legacy_sections:
        return "ESKI_PROSPEKTUS", legacy_sections

    return "KT", kt_sections


def chunk_text(text: str, chunk_size: int = 650, overlap: int = 100) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= chunk_size:
        return [text] if len(text) > 30 else []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            split_at = text.rfind(". ", start + int(chunk_size * 0.6), end)
            end = (split_at + 1) if split_at != -1 else text.rfind(" ", start + int(chunk_size * 0.6), end)
            if end <= start:
                end = start + chunk_size
        chunk = text[start:end].strip()
        if len(chunk) > 30:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def make_unique_id(base_slug: str, bolum_key: str, idx: int, seen_ids: set[str]) -> str:
    candidate = f"{base_slug}_{slugify(bolum_key)}_{idx}"
    if candidate not in seen_ids:
        seen_ids.add(candidate)
        return candidate
    suffix = 2
    while f"{candidate}_{suffix}" in seen_ids:
        suffix += 1
    unique_id = f"{candidate}_{suffix}"
    seen_ids.add(unique_id)
    return unique_id


def parse_all_pdfs(raw_dir: Path) -> tuple[list[dict], list[tuple[str, str]]]:
    pdf_files = sorted(raw_dir.glob("*.pdf"))
    dataset: list[dict] = []
    errors: list[tuple[str, str]] = []

    for pdf_file in tqdm(pdf_files, desc="PDF ayrıştırılıyor", unit="pdf"):
        try:
            raw_text = extract_text_from_pdf(pdf_file)
            if len(raw_text) < 100:
                errors.append((pdf_file.name, "Metin çok kısa veya taranmış (OCR'sız) PDF"))
                continue
            doc_format, parsed = parse_document(raw_text)
            ilac_key = slugify(pdf_file.stem)
            etken_madde = extract_active_ingredient(raw_text, ilac_key)
            ilac_adi = pdf_file.stem.replace("_", " ").replace("-", " ").title()
            dataset.append(
                {
                    "ilac_adi": ilac_adi,
                    "ilac_slug": ilac_key,
                    "etken_madde": etken_madde,
                    "dosya": pdf_file.name,
                    "format": doc_format,
                    "bolumler": parsed,
                }
            )
        except Exception as exc:
            errors.append((pdf_file.name, str(exc)))

    return dataset, errors


def build_chunks(dataset: list[dict]) -> tuple[list[str], list[dict], list[str]]:
    documents: list[str] = []
    metadatas: list[dict] = []
    ids: list[str] = []
    seen_ids: set[str] = set()

    for ilac in dataset:
        ilac_adi = ilac["ilac_adi"]
        ilac_slug = ilac.get("ilac_slug") or slugify(ilac_adi)
        etken = ilac["etken_madde"]
        for bolum_key, metin in ilac["bolumler"].items():
            etiket = BOLUM_ETIKETLERI.get(bolum_key, bolum_key)
            for idx, parca in enumerate(chunk_text(metin)):
                documents.append(f"[İlaç: {ilac_adi} ({etken}) | Bölüm: {etiket}]\n{parca}")
                metadatas.append(
                    {
                        "ilac_adi": ilac_adi,
                        "etken_madde": etken,
                        "bolum": bolum_key,
                        "format": ilac["format"],
                        "chunk_index": idx,
                    }
                )
                ids.append(make_unique_id(ilac_slug, bolum_key, idx, seen_ids))

    return documents, metadatas, ids


def index_to_chromadb(
    documents: list[str],
    metadatas: list[dict],
    ids: list[str],
    chroma_dir: Path,
    batch_size: int = 250,
) -> int:
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    embed_fn = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

    total = len(documents)
    with tqdm(total=total, desc="ChromaDB indeksleniyor", unit="chunk") as pbar:
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            collection.add(
                documents=documents[start:end],
                metadatas=metadatas[start:end],
                ids=ids[start:end],
            )
            pbar.update(end - start)

    return collection.count()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ham PDF prospektüslerini işler ve ChromaDB'ye indeksler.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR, help="Ham PDF klasörü")
    parser.add_argument("--out-json", type=Path, default=OUT_PATH, help="Çıktı JSON dosya yolu")
    parser.add_argument("--chroma-dir", type=Path, default=CHROMA_DIR, help="ChromaDB dizini")
    parser.add_argument("--batch-size", type=int, default=250, help="ChromaDB ekleme batch boyutu")
    parser.add_argument(
        "--skip-chroma",
        action="store_true",
        help="Yalnızca PDF ayrıştırma ve JSON kaydını çalıştır (ChromaDB indeksleme yapma)",
    )
    args = parser.parse_args()

    if not args.raw_dir.exists():
        raise SystemExit(f"PDF klasörü bulunamadı: {args.raw_dir}")

    dataset, errors = parse_all_pdfs(args.raw_dir)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    empty_sections = [d["dosya"] for d in dataset if not d["bolumler"]]
    print(f"\nPDF ayrıştırma tamamlandı: {len(dataset)} başarılı, {len(errors)} hata.")
    if empty_sections:
        print(f"Uyarı: Bölüm tespit edilemeyen dosya sayısı: {len(empty_sections)} -> {empty_sections[:10]}")
    if errors:
        print("Hatalı PDF'ler:")
        for fname, reason in errors:
            print(f"  - {fname}: {reason}")
    print(f"JSON kaydedildi: {args.out_json}")

    if args.skip_chroma:
        return

    documents, metadatas, ids = build_chunks(dataset)
    if not documents:
        print("İndekslenecek chunk bulunamadı; ChromaDB güncellenmedi.")
        return

    indexed_count = index_to_chromadb(
        documents=documents,
        metadatas=metadatas,
        ids=ids,
        chroma_dir=args.chroma_dir,
        batch_size=args.batch_size,
    )
    print(f"Tamamlandı! {len(dataset)} ilaç ve {indexed_count} chunk ChromaDB'ye indekslendi.")


if __name__ == "__main__":
    main()
