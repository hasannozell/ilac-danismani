"""Klinik NLP ve Hibrit RAG çekirdeği.

İçerik:
- Türkçe metin normalizasyonu, noktasız 'ı' düzeltme, tuz/hidrat kök etken çıkarma
- Farmakolojik sınıf köprüsü (24 sınıf) ve yüksek riskli sınıf çifti kuralları
- Yazım hatası toleranslı (fuzzy) ilaç/marka/katalog tespit motoru
- Soru niyeti yönlendirmeli Hibrit RAG (Vektör + BM25/Anahtar Kelime Reranking)
- Çoklu İlaç (2-6 ilaç) İkili Etkileşim Matrisi analiz motoru
- Kalibreli Hibrit Klinik Risk Değerlendirici (BERTurk v2 + acil kırmızı bayraklar)
"""

from __future__ import annotations

import difflib
import gzip
import itertools
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

try:
    import chromadb
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
except ImportError:
    chromadb = None
    SentenceTransformerEmbeddingFunction = None

try:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
except ImportError:
    torch = None
    AutoModelForSequenceClassification = None
    AutoTokenizer = None

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"
PROCESSED_JSON = BASE_DIR / "data" / "processed" / "prospektusler.json"
PROCESSED_JSON_GZ = BASE_DIR / "data" / "processed" / "prospektusler.json.gz"
CATALOG_PATH = BASE_DIR / "data" / "titck_catalog.json"
CLASSIFIER_DIR = BASE_DIR / "models" / "berturk_klinik_siniflandirici"

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = "prospektusler"

TR_ASCII_MAP = str.maketrans("çğıöşü", "cgiosu")

YOK_SAYILAN_KELIMELER = {
    "birlikte", "beraber", "aynı", "anda", "içilir", "alınır", "kullanılır",
    "etkileşim", "etkileşimi", "var", "yok", "olur", "olmaz", "nedir", "nasıl",
    "neden", "niye", "bunu", "bunun", "bununla", "onunla", "bundan", "ondan",
    "şununla", "peki", "yani", "zaten", "sadece", "acaba", "lütfen", "merhaba",
    "selam", "teşekkür", "hocam", "evet", "hayır", "ilaç", "ilacı", "ilaçlar",
    "diğer", "başka", "alkol", "alkolle", "bira", "şarap", "sigara", "yemek",
    "yemekten", "yemekle", "karnına", "kahve", "çay", "süt", "greyfurt", "su",
    "hamile", "hamilelik", "hamilelikte", "hamileliğimin", "gebe", "gebelik",
    "gebelikte", "emzirme", "emziren", "emzirirken", "bebek", "çocuk", "yaşlı",
    "üstüne", "üzerine", "sonra", "önce", "arayla", "zararlı", "sakıncalı",
    "uygun", "mide", "midem", "mideye", "midemde", "dokunur", "ağrı", "ağrısı",
    "ağrısına", "ateş", "baş", "başım", "başımda", "boğaz", "boğazım", "diş",
    "dişim", "karın", "kas", "eklem", "bel", "sırt", "sırtım", "kafa", "göz",
    "yüz", "yüzüm", "kalp", "tansiyon", "şeker", "böbrek", "karaciğer", "astım",
    "alerji", "migren", "adet", "grip", "nezle", "öksürük", "soğuk", "algınlığı",
    "enfeksiyon", "enfeksiyonunda", "iltihap", "ishal", "kabız", "bulantı",
    "kusma", "antibiyotik", "doktor", "doktorla", "eczacı", "günlük", "gece",
    "sabah", "akşam", "öğlen", "bugün", "dün", "yarın", "gün", "günde", "saat",
    "hafta", "kez", "defa", "tane", "tablet", "kapsül", "şurup", "sprey",
    "damla", "krem", "jel", "hap", "doz", "saşe", "prospektüs", "bilgi", "yan",
    "etki", "etkisi", "etkileri", "zarar", "fayda", "risk", "uyarı", "dikkat",
    "kesin", "normal", "olabilir", "gerekir", "sorun", "sıkıntı", "geçer",
    "keser", "düşürür", "almak", "içmek", "kullanmak", "kullanıyorum",
    "alıyorum", "içiyorum", "içtim", "aldım", "kullandım", "başladım",
    "bıraktım", "verdiler", "yazdı", "önerdi", "verdi", "ben", "sen", "biz",
    "siz", "ama", "fakat", "çünkü", "için", "gibi", "kadar", "daha", "çok",
    "bir", "iki", "üç", "dört", "beş", "bu", "şu", "ne", "hiç", "her", "bazı",
    "tüm", "kendi", "biri", "hem", "ve", "ile", "veya", "ya", "de", "da", "ise",
    "eğer", "olarak", "olan", "olup", "olsa", "diye", "der", "iyi", "kötü",
    "acil", "hemen", "ağır", "hafif", "fazla", "eksik", "tam", "yarım", "yarı",
    "tek", "çift", "kısa", "uzun", "eski", "yeni", "aç", "tok", "sade", "aktif",
    "plus", "forte", "fort", "extra", "cold", "hot", "max", "mini", "mega",
    "oral", "demir", "çinko", "tuz", "yağ", "kan", "ses", "söz", "ara", "son",
    "ilk", "üst", "alt", "sağ", "sol", "set", "ayında", "ayda", "siyah",
    "dışkı", "kanaması", "belirtisi", "şişti", "nefes", "alamıyorum",
    "yapmalıyım", "yavaşladı", "bayılacak", "gibiyim", "atışım", "saklanmalıdır",
    "saklanır", "gelir", "yapar", "oldu", "oluyor", "nelerdir", "neler", "kaç",
    "kullanabilir", "içebilir", "alabilir", "yolu", "idrar", "doğum", "kontrol",
    "hapı", "etkilenir", "kullanırken", "aldıktan", "içtikten", "kullanınca",
    "atisi", "atisim", "kanamasi", "belirtisi", "uyku", "kilo", "aldirir",
}

FIIL_EKLERI = (
    "bilir", "bilirim", "ilir", "ılır", "ulur", "ülür",
    "alır", "içer", "eder", "yapar", "miyim", "mıyım",
    "muyum", "müyüm", "sem", "sam", "mek", "mak",
    "yorum", "yor", "dik", "dık", "duk", "dük",
    "malı", "meli", "malıyım", "meliyim", "tikten", "tıktan", "duktan", "dükten",
)

TURKCE_EK_COKLU = (
    "lerden", "lardan", "lerin", "larin",
    "ten", "tan", "den", "dan", "nin", "nun", "yle", "yla",
    "ler", "lar", "lik", "luk", "siz", "suz",
    "in", "un", "yi", "yu", "ye", "ya", "de", "da", "te", "ta", "le", "la",
)
TURKCE_EK_TEKLI = ("i", "u", "e", "a")

ORAL_KATALOG_KELIMELERI = ("tablet", "kapsul", "film", "sase", "surup", "suspansiyon", "draje", "efervesan")

TURKCE_NOKTASIZ_I_KELIMELER = {
    "aşı", "aşısı", "ağacı", "ağır", "altın", "arı", "arıtılmış", "ayrılmış",
    "bağlı", "balık", "buzağı", "çınar", "çıkarılmış", "dış", "fındık",
    "fıstık", "ıhlamur", "ılık", "ısırgan", "ısıtılmış", "kabuğu", "karışım",
    "karışımı", "karşımı", "katı", "katranı", "kına", "kırk", "kırmızı",
    "kısa", "kısmi", "kıyılmış", "kızıl", "kurutulmuş", "mısır", "parçalanmış",
    "saflaştırılmış", "sakız", "sarı", "sarımsak", "sarmaşığı", "sığır",
    "sığla", "sıvı", "tarçın", "tıbbi", "yaprağı", "yağı", "yılan", "zayıflatılmış",
}

TUZ_VE_HIDRAT_KELIMELERI = {
    "sodyum", "potasyum", "kalsiyum", "magnezyum", "aluminyum", "cinko", "lityum", "demir",
    "hidroklorur", "dihidroklorur", "monohidroklorur", "klorhidrat", "hidrobromur",
    "sulfat", "hemisulfat", "bisulfat", "maleat", "meleat", "tartarat", "bitartarat",
    "suksinat", "hemisuksinat", "mesilat", "besilat", "fumarat", "hemifumarat", "hemifumarati",
    "sitrat", "fosfat", "difosfat", "asetat", "propionat", "propiyonat", "butirat", "valerat",
    "furoat", "dipropionat", "dipropiyonat", "asetonid", "benzoat", "bromur", "klorur",
    "iyodur", "nitrat", "karbonat", "bikarbonat", "glukonat", "laktat", "okzalat", "pamoat",
    "tosilat", "stearat", "palmitat", "trometamol", "meglumin", "olamin", "disodyum",
    "trisodyum", "monosodyum", "dikalsiyum", "seskihidrat", "trihidrat", "dihidrat",
    "monohidrat", "hemihidrat", "pentahidrat", "heksahidrat", "tetrahidrat", "heptahidrat",
    "oktahidrat", "nonahidrat", "dekahidrat", "hidrat", "anhidr", "anhidroz", "susuz",
    "mikronize", "kristalize", "kuru", "sivi", "konsantre", "cozelti", "toz", "tuzu", "bazi",
    "sodyumu", "potasyumu", "kalsiyumu", "hidrokloruru", "sulfati", "medoksomil", "aksetil",
    "proksetil", "pivoksil", "sileksetil", "etil", "metil", "erbumin", "erbumine", "arjinin",
    "lizin", "adipat", "esilat", "isetiyonat", "malat", "salisilat", "tannat", "teoklat",
    "undesilenat", "kaproat", "enantat", "dekanoat", "sipionat", "izokaproat", "pivalat",
    "tuzlari", "ekstresi", "ekstrakti", "kompleksi", "esdeger", "asidi",
}
GENEL_KOK_DISLA = {"vitamin", "vitamini", "asit", "ekstresi", "ilac", "tuzu", "kompleksi"}

YAYGIN_ESKI_MARKALAR = {
    "coumadin": ("Coumadin", "varfarin"),
    "kumadin": ("Coumadin", "varfarin"),
    "orfarin": ("Orfarin", "varfarin"),
    "roaccutane": ("Roaccutane", "izotretinoin"),
    "zovirax": ("Zovirax", "asiklovir"),
}

# --- Farmakolojik Sınıf Sözlüğü (prospektüslerde sınıf adıyla geçen etkileşimler için) ---
FARMAKOLOJIK_SINIFLAR: dict[str, dict] = {
    "nsaii": {
        "ad": "NSAİİ (İltihap ve Ağrı Kesici)",
        "etken_kokleri": (
            "naproksen", "ibuprofen", "diklofenak", "flurbiprofen", "deksketoprofen",
            "ketoprofen", "etodolak", "meloksikam", "tenoksikam", "piroksikam",
            "indometazin", "nimesulid", "aseklofenak", "selekoksib", "etorikoksib",
            "loksoprofen", "tiyaprofenik", "mefenamik", "lornoksikam", "ketorolak",
        ),
        "kt_terimleri": ("nsai", "steroid olmayan", "antiinflamatuvar", "agri kesici", "naproksen", "ibuprofen", "diklofenak"),
    },
    "antiagregan": {
        "ad": "Antiagregan (Kan Sulandırıcı)",
        "etken_kokleri": ("asetilsalisilik", "klopidogrel", "tikagrelor", "prasugrel", "tiklopidin", "dipiridamol"),
        "kt_terimleri": ("asetilsalisilik", "aspirin", "antiagregan", "trombosit", "kan sulandir", "klopidogrel"),
    },
    "antikoagulan": {
        "ad": "Antikoagülan (Pıhtılaşma Önleyici)",
        "etken_kokleri": (
            "varfarin", "rivaroksaban", "apiksaban", "dabigatran", "edoksaban",
            "enoksaparin", "heparin", "tinzaparin", "bemiparin", "fondaparinuks",
        ),
        "kt_terimleri": ("antikoagulan", "pihtilasma", "varfarin", "kumarin", "kan sulandir", "heparin"),
    },
    "beta_blokor": {
        "ad": "Beta Blokör (Tansiyon / Kalp)",
        "etken_kokleri": (
            "metoprolol", "bisoprolol", "nebivolol", "propranolol", "karvedilol",
            "atenolol", "sotalol", "esmolol", "betaksolol", "timolol", "labetalol",
        ),
        "kt_terimleri": ("beta blokor", "beta-blokor", "yuksek tansiyon", "metoprolol", "propranolol"),
    },
    "ace_inhibitoru": {
        "ad": "ACE İnhibitörü (Tansiyon)",
        "etken_kokleri": (
            "ramipril", "perindopril", "enalapril", "lisinopril", "fosinopril",
            "kaptopril", "trandolapril", "benazepril", "silazapril", "kinapril", "zofenopril",
        ),
        "kt_terimleri": ("ace inhibitor", "anjiyotensin donusturucu", "yuksek tansiyon", "ramipril"),
    },
    "arb": {
        "ad": "ARB (Anjiyotensin II Blokörü)",
        "etken_kokleri": ("valsartan", "losartan", "kandesartan", "telmisartan", "olmesartan", "irbesartan", "azilsartan"),
        "kt_terimleri": ("anjiyotensin ii", "anjiyotensin reseptor", "yuksek tansiyon", "losartan", "valsartan"),
    },
    "kalsiyum_kanal_blokoru": {
        "ad": "Kalsiyum Kanal Blokörü",
        "etken_kokleri": ("amlodipin", "nifedipin", "lerkanidipin", "diltiazem", "verapamil", "felodipin", "nitrendipin", "benidipin"),
        "kt_terimleri": ("kalsiyum kanal", "kalsiyum antagonist", "diltiazem", "verapamil", "amlodipin"),
    },
    "diuretik": {
        "ad": "Diüretik (İdrar Söktürücü)",
        "etken_kokleri": ("furosemid", "hidroklorotiyazid", "indapamid", "spironolakton", "torasemid", "klortalidon", "amilorid", "eplerenon"),
        "kt_terimleri": ("diuretik", "idrar sokturucu", "furosemid", "tiyazid"),
    },
    "ssri": {
        "ad": "SSRI Antidepresan",
        "etken_kokleri": ("essitalopram", "sitalopram", "sertralin", "fluoksetin", "paroksetin", "fluvoksamin"),
        "kt_terimleri": ("ssri", "serotonin geri alim", "antidepresan", "depresyon"),
    },
    "snri": {
        "ad": "SNRI Antidepresan",
        "etken_kokleri": ("venlafaksin", "duloksetin", "desvenlafaksin", "milnasipran"),
        "kt_terimleri": ("snri", "serotonin", "antidepresan", "depresyon"),
    },
    "kortikosteroid": {
        "ad": "Kortikosteroid (Kortizon)",
        "etken_kokleri": (
            "metilprednizolon", "prednizolon", "prednizon", "deksametazon", "betametazon",
            "hidrokortizon", "triamsinolon", "deflazakort", "fludrokortizon",
        ),
        "kt_terimleri": ("kortikosteroid", "steroid", "kortizon", "prednizolon"),
    },
    "ppi": {
        "ad": "Proton Pompa İnhibitörü (Mide Koruyucu)",
        "etken_kokleri": ("esomeprazol", "lansoprazol", "pantoprazol", "omeprazol", "rabeprazol", "dekslansoprazol"),
        "kt_terimleri": ("proton pompa", "mide asidi", "omeprazol", "esomeprazol", "lansoprazol"),
    },
    "statin": {
        "ad": "Statin (Kolesterol Düşürücü)",
        "etken_kokleri": ("atorvastatin", "rosuvastatin", "simvastatin", "pitavastatin", "pravastatin", "fluvastatin", "lovastatin"),
        "kt_terimleri": ("statin", "kolesterol", "atorvastatin", "simvastatin"),
    },
    "kinolon": {
        "ad": "Kinolon Antibiyotik",
        "etken_kokleri": ("siprofloksasin", "levofloksasin", "moksifloksasin", "ofloksasin", "norfloksasin", "gemifloksasin"),
        "kt_terimleri": ("kinolon", "florokinolon", "siprofloksasin", "levofloksasin"),
    },
    "makrolid": {
        "ad": "Makrolid Antibiyotik",
        "etken_kokleri": ("klaritromisin", "azitromisin", "eritromisin", "roksitromisin", "spiramisin", "diritromisin"),
        "kt_terimleri": ("makrolid", "klaritromisin", "eritromisin", "azitromisin"),
    },
    "penisilin": {
        "ad": "Penisilin / Beta-Laktam Antibiyotik",
        "etken_kokleri": ("amoksisilin", "ampisilin", "sultamisilin", "penisilin", "piperasilin"),
        "kt_terimleri": ("penisilin", "beta laktam", "amoksisilin"),
    },
    "antidiyabetik": {
        "ad": "Antidiyabetik (Şeker İlacı)",
        "etken_kokleri": (
            "metformin", "gliklazid", "glimepirid", "glibenklamid", "pioglitazon",
            "sitagliptin", "vildagliptin", "linagliptin", "empagliflozin", "dapagliflozin", "repaglinid",
        ),
        "kt_terimleri": ("diyabet", "seker hastaligi", "sulfonilure", "kan sekeri", "hipoglisemi", "metformin"),
    },
    "opioid": {
        "ad": "Opioid Ağrı Kesici",
        "etken_kokleri": ("tramadol", "kodein", "fentanil", "morfin", "oksikodon", "hidromorfon", "petidin", "tapentadol"),
        "kt_terimleri": ("opioid", "narkotik", "tramadol", "morfin", "merkezi sinir"),
    },
    "benzodiazepin": {
        "ad": "Benzodiazepin (Sakinleştirici)",
        "etken_kokleri": ("alprazolam", "lorazepam", "diazepam", "klonazepam", "midazolam", "bromazepam", "medazepam"),
        "kt_terimleri": ("benzodiazepin", "sakinlestirici", "sedatif", "merkezi sinir"),
    },
    "antikonvulzan": {
        "ad": "Antiepileptik / Nöropatik İlaç",
        "etken_kokleri": (
            "pregabalin", "gabapentin", "karbamazepin", "valproik", "valproat",
            "levetirasetam", "lamotrijin", "topiramat", "fenitoin", "okskarbazepin",
        ),
        "kt_terimleri": ("antiepileptik", "epilepsi", "sara", "fenitoin", "karbamazepin", "hidantoin"),
    },
    "parasetamol": {
        "ad": "Parasetamol (Ağrı Kesici / Ateş Düşürücü)",
        "etken_kokleri": ("parasetamol",),
        "kt_terimleri": ("parasetamol", "asetaminofen"),
    },
    "immunsupresan": {
        "ad": "Bağışıklık Baskılayıcı (İmmünsüpresan)",
        "etken_kokleri": ("metotreksat", "siklosporin", "takrolimus", "azatiyoprin", "mikofenolat", "leflunomid", "siklofosfamid"),
        "kt_terimleri": ("metotreksat", "siklosporin", "takrolimus", "bagisiklik"),
    },
    "lityum": {
        "ad": "Lityum",
        "etken_kokleri": ("lityum",),
        "kt_terimleri": ("lityum",),
    },
    "kalp_glikozidi": {
        "ad": "Kalp Glikozidi (Digoksin)",
        "etken_kokleri": ("digoksin",),
        "kt_terimleri": ("digoksin", "glikozid"),
    },
}

# Klinik olarak iyi bilinen sınıf çifti etkileşimleri (KT parçalarıyla birlikte değerlendirilir)
SINIF_CIFTI_ETKILESIMLERI: dict[tuple[str, str], tuple[str, str]] = {
    ("antikoagulan", "nsaii"): ("yuksek", "Kan sulandırıcı (antikoagülan) + NSAİİ birlikte kullanımında ciddi mide-bağırsak kanama riski artar."),
    ("antiagregan", "nsaii"): ("yuksek", "Antiagregan (örn. aspirin) + NSAİİ birlikte kullanımında mide ülseri ve kanama riski artar."),
    ("antiagregan", "antikoagulan"): ("yuksek", "İki farklı kan sulandırıcı grubunun birlikte kullanımı ciddi kanama riskini belirgin artırır."),
    ("nsaii", "nsaii"): ("yuksek", "İki farklı NSAİİ ağrı kesicinin aynı anda kullanımı önerilmez; mide kanaması ve böbrek hasarı riskini artırır."),
    ("kortikosteroid", "nsaii"): ("yuksek", "Kortizon (steroid) + NSAİİ birlikteliği mide ülseri ve kanama riskini önemli ölçüde artırır."),
    ("nsaii", "ssri"): ("dikkat", "SSRI antidepresan + NSAİİ birlikte kullanımında sindirim sistemi kanama riski artabilir."),
    ("nsaii", "snri"): ("dikkat", "SNRI antidepresan + NSAİİ birlikte kullanımında sindirim sistemi kanama riski artabilir."),
    ("beta_blokor", "nsaii"): ("dikkat", "NSAİİ'ler beta blokörlerin tansiyon düşürücü etkisini azaltabilir."),
    ("ace_inhibitoru", "nsaii"): ("dikkat", "NSAİİ'ler ACE inhibitörlerinin etkisini azaltabilir ve böbrek fonksiyonlarını zorlayabilir."),
    ("arb", "nsaii"): ("dikkat", "NSAİİ'ler ARB grubu tansiyon ilaçlarının etkisini azaltabilir ve böbrek yükünü artırabilir."),
    ("diuretik", "nsaii"): ("dikkat", "NSAİİ'ler idrar söktürücülerin etkisini azaltabilir ve böbrek hasarı riskini artırabilir."),
    ("immunsupresan", "nsaii"): ("yuksek", "NSAİİ'ler metotreksat/siklosporin gibi bağışıklık baskılayıcıların toksisite riskini artırabilir."),
    ("lityum", "nsaii"): ("yuksek", "NSAİİ'ler kandaki lityum düzeyini yükseltip yan etki/toksisite riskini artırabilir."),
    ("kinolon", "nsaii"): ("dikkat", "NSAİİ + kinolon antibiyotik birlikte kullanımında nöbet (konvülsiyon) riskinde artış bildirilebilir."),
    ("benzodiazepin", "opioid"): ("yuksek", "Opioid + benzodiazepin birlikteliği aşırı uyku hali ve solunum baskılanması riski taşır."),
    ("opioid", "ssri"): ("yuksek", "SSRI + opioid (özellikle tramadol) birlikteliğinde serotonin sendromu riski artabilir."),
    ("opioid", "snri"): ("yuksek", "SNRI + opioid birlikteliğinde serotonin sendromu riski artabilir."),
    ("snri", "ssri"): ("yuksek", "İki serotonerjik antidepresanın birlikte kullanımı serotonin sendromu riski taşır."),
    ("ace_inhibitoru", "arb"): ("yuksek", "ACE inhibitörü + ARB birlikte kullanımı böbrek yetmezliği ve potasyum yüksekliği riskini artırır."),
    ("parasetamol", "parasetamol"): ("yuksek", "Aynı etken maddeyi (parasetamol) içeren iki ilacın birlikte alınması günlük doz aşımı ve karaciğer hasarı riski yaratır."),
    ("makrolid", "statin"): ("dikkat", "Makrolid antibiyotikler bazı statinlerin kan düzeyini artırarak kas ağrısı/hasarı riskini yükseltebilir."),
    ("antikoagulan", "ssri"): ("dikkat", "Antikoagülan + SSRI birlikteliğinde kanama eğilimi artabilir."),
    ("antikoagulan", "kortikosteroid"): ("yuksek", "Antikoagülan + kortikosteroid birlikteliğinde mide-bağırsak kanaması riski artar."),
    ("antiagregan", "ppi"): ("dikkat", "Bazı mide koruyucular (özellikle omeprazol/esomeprazol) klopidogrelin etkisini azaltabilir."),
}

ACIL_KIRMIZI_BAYRAK_DESENLERI = (
    r"nefes\s+alam",
    r"(?:yuz|bogaz|dudak|dil)\w*\s+sis",
    r"kan\s+kus",
    r"siyah\s+diski",
    r"mide\s+kanama",
    r"bayil",
    r"gogus\s+agri",
    r"kalp\s+atis\w*\s+(?:cok\s+)?(?:yavas|dur|hizl)",
    r"asiri\s+doz|fazla\s+(?:ictim|aldim)",
    r"anafilaks|siddetli\s+alerj",
)

BOLUM_NIYET_ANAHTARLARI: dict[str, tuple[str, ...]] = {
    "nasil_kullanilir": (
        "kac tane", "kac kez", "gunde kac", "en fazla", "doz", "ac mi", "tok mu",
        "ac karnina", "tok karnina", "yemekten", "yemekle", "nasil kullan", "nasil ic", "saat ara", "unutur",
    ),
    "olasi_yan_etkiler": (
        "yan etki", "uyku yap", "bulanti", "ishal", "kabiz", "kilo", "dokuntu",
        "bas donmesi", "carpinti", "mideye dokun", "zarar", "sac dok",
    ),
    "saklanmasi": ("sakla", "dolap", "buzdolab", "derece", "son kullanma", "oda sicak"),
    "dikkat_edilmesi_gerekenler": (
        "ac mi", "tok mu", "yemek", "yiyecek", "icecek", "hamile", "gebe", "emzir",
        "alkol", "bobrek", "karaciger", "arac", "makine", "alerji", "ulser", "gastrit",
        "tansiyon", "kalp", "kimler kullanamaz",
    ),
    "nedir_ne_icin_kullanilir": ("nedir", "ne icin", "ne ise yarar", "iyi gelir mi", "hangi hastalik"),
    "ilac_etkilesimleri": ("birlikte", "beraber", "ayni anda", "etkiles", "ustune", "dogum kontrol", "greyfurt"),
}

SORGU_ESANLAM_GENISLETME: list[tuple[tuple[str, ...], str]] = [
    (
        ("ac mi", "tok mu", "ac karnina", "tok karnina", "yemek", "yiyecek"),
        "yiyecek ve içecek ile kullanılması besinler yemeklerden önce yemeklerden sonra aç karnına tok karnına",
    ),
    (
        ("kac tane", "kac kez", "en fazla", "doz", "gunde"),
        "uygun kullanım ve doz uygulama sıklığı günlük en yüksek doz tablet saat ara",
    ),
    (("hamile", "gebe"), "hamilelik gebelik üç aylık dönem"),
    (("emzir",), "emzirme anne sütü"),
    (("alkol", "bira", "sarap"), "alkol yiyecek ve içecek karaciğer"),
]


def sorgu_genislet(soru: str) -> str:
    """Günlük hasta ifadelerini resmi TİTCK prospektüs başlık terimleriyle zenginleştirir."""
    alt = norm_key(soru)
    ekler = []
    for tetikler, ek in SORGU_ESANLAM_GENISLETME:
        if any(t in alt for t in tetikler):
            ekler.append(ek)
    return f"{soru} {' '.join(ekler)}".strip() if ekler else soru

HASTA_PROFIL_ETIKETLERI: dict[str, tuple[str, str]] = {
    "hamilelik": ("Hamilelik", "hamilelik gebelik kullanımı kontrendikasyon"),
    "emzirme": ("Emzirme", "emzirme anne sütü kullanımı"),
    "mide": ("Mide Hassasiyeti / Ülser", "mide ülser kanama gastrit sindirim sistemi"),
    "bobrek_karaciger": ("Böbrek / Karaciğer Rahatsızlığı", "böbrek karaciğer yetmezliği doz ayarlaması"),
    "kan_sulandirici": ("Kan Sulandırıcı Kullanımı", "kan sulandırıcı varfarin antikoagülan kanama etkileşim"),
}


def norm_key(text: str) -> str:
    """Türkçe büyük/küçük I/İ/ı ve aksan farklarını aramada eşitler."""
    s = (text or "").replace("İ", "i").replace("I", "i").replace("\u0307", "").lower()
    s = s.translate(TR_ASCII_MAP)
    return re.sub(r"\s+", " ", s).strip()


YOK_SAYILAN_NORM = {norm_key(k) for k in YOK_SAYILAN_KELIMELER}
FIIL_EKLERI_NORM = tuple(norm_key(k) for k in FIIL_EKLERI)


def ilac_yazi_duzelt(text: str) -> str:
    if not text:
        return ""
    if "ı" not in text:
        return re.sub(r"\s+", " ", text).strip()

    def _kelime_duzelt(m: re.Match) -> str:
        kelime = m.group(0)
        if "ı" not in kelime:
            return kelime
        alt = kelime.replace("İ", "i").replace("I", "ı").lower()
        if alt in TURKCE_NOKTASIZ_I_KELIMELER or alt.endswith(("lığı", "ağı", "ığı", "tılmış", "rılmış", "yılmış")):
            return kelime
        return kelime.replace("ı", "i")

    duz = re.sub(r"[A-Za-zÇĞİÖŞÜçğıöşü]+", _kelime_duzelt, text)
    return re.sub(r"\s+", " ", duz).strip()


def slugify_norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", norm_key(text)).strip("_")


def etken_key_olustur(etken: str) -> str:
    parcalar = re.split(r"[,;+/\n]|\bve\b", norm_key(etken or ""))
    temizler = sorted({slugify_norm(p) for p in parcalar if slugify_norm(p) and slugify_norm(p) != "ilac"})
    return "+".join(temizler)


def kok_etken_key_olustur(etken: str) -> str:
    parcalar = re.split(r"[,;+/\n]|\bve\b", norm_key(etken or ""))
    temizler = []
    for p in parcalar:
        toks = [t for t in re.findall(r"[a-z0-9]+", p) if t]
        if not toks:
            continue
        tuz_haric = [t for t in toks if t not in TUZ_VE_HIDRAT_KELIMELERI]
        if tuz_haric:
            kok = "_".join(tuz_haric)
        else:
            hidratsiz = [
                t for t in toks
                if not t.endswith("hidrat")
                and t not in {"anhidr", "anhidroz", "susuz", "kristalize", "mikronize", "tuzu", "cozelti", "toz"}
            ]
            kok = "_".join(hidratsiz or toks)
        if kok and kok not in GENEL_KOK_DISLA:
            temizler.append(kok)
    sonuc = "+".join(sorted(set(temizler)))
    return "" if sonuc in GENEL_KOK_DISLA else sonuc


def farmakolojik_siniflar_bul(etken_madde: str) -> list[str]:
    norm = norm_key(etken_madde)
    if not norm or norm == "belirtilmemis":
        return []
    siniflar = []
    for sinif_kodu, bilgi in FARMAKOLOJIK_SINIFLAR.items():
        if any(kok in norm for kok in bilgi["etken_kokleri"]):
            siniflar.append(sinif_kodu)
    return siniflar


def sinif_etkilesim_terimleri(sinif_kodlari: list[str]) -> list[str]:
    terimler = []
    for kod in sinif_kodlari:
        bilgi = FARMAKOLOJIK_SINIFLAR.get(kod)
        if bilgi:
            terimler.extend(bilgi["kt_terimleri"])
    return list(dict.fromkeys(terimler))


def tarih_sirasi(tarih_str: str) -> tuple[int, int, int]:
    s = str(tarih_str or "").strip()
    m = re.match(r"^(\d{1,2})[./\-](\d{1,2})[./\-](\d{4})$", s)
    if m:
        return (int(m.group(3)), int(m.group(2)), int(m.group(1)))
    m = re.match(r"^(\d{4})[./\-](\d{1,2})[./\-](\d{1,2})", s)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    return (0, 0, 0)


def gorunum_ad(raw_ad: str) -> str:
    s = re.sub(r"\(([^()]+)\)\s*\(\1\)", r"(\1)", raw_ad or "", flags=re.IGNORECASE)
    return ilac_yazi_duzelt(re.sub(r"\s+", " ", s).strip())


def base_marka_norm(raw_ad: str) -> str:
    s = re.sub(r"\([^)]*\)", " ", raw_ad or "")
    s = re.sub(r"#[0-9a-f]{4}\b", " ", s, flags=re.IGNORECASE)
    return re.sub(r"[^a-z0-9]+", " ", norm_key(s)).strip()


def etken_temizle(etken: str) -> str:
    temiz = re.sub(r"(?i)^.*?eşdeğer\s+", "", etken or "")
    temiz = re.sub(
        r"(?i)\b(her\s+(?:bir\s+|1\s+)?(enterik\s+)?(film\s+)?(kaplı\s+)?(tablet(?:te)?|kapsül(?:de)?|ml|ölçek|saşe)|etkin\s+madde\s+olarak|içerir)\b",
        "",
        temiz,
    )
    temiz = re.sub(r"(?i)^(?:te|de|da|tte|nda|nde)\s*;\s*", "", temiz.strip())
    temiz = re.sub(r"\s+", " ", temiz).strip(" .,;:-")
    return ilac_yazi_duzelt(temiz or (etken or "belirtilmemiş"))


def etkilesim_sorusu_mu(mesaj: str) -> bool:
    alt = norm_key(mesaj)
    return any(
        k in alt
        for k in (
            "birlikte", "beraber", "ayni anda", "etkiles", "ustune",
            "icilir mi", "alinir mi", "kullanilir mi", "icer miyim", "alir miyim",
        )
    )


def soru_bolum_niyeti(mesaj: str) -> list[str]:
    alt = norm_key(mesaj)
    hedefler = []
    for bolum, anahtarlar in BOLUM_NIYET_ANAHTARLARI.items():
        if any(a in alt for a in anahtarlar):
            hedefler.append(bolum)
    return hedefler


def _lexical_bm25_benzeri_skor(sorgu: str, belge: str) -> float:
    """Sorgu ve belge arasındaki anlamlı kelime örtüşmesini BM25 benzeri doygun skorla hesaplar."""
    sorgu_tok = [t for t in re.findall(r"[a-z0-9]{4,}", norm_key(sorgu)) if t not in YOK_SAYILAN_NORM]
    if not sorgu_tok:
        sorgu_tok = [t for t in re.findall(r"[a-z0-9]{4,}", norm_key(sorgu))]
    if not sorgu_tok:
        return 0.0
    alt_belge = norm_key(belge)
    uzunluk_norm = math.log(1.0 + len(alt_belge) / 250.0)
    eslesen = 0.0
    for t in set(sorgu_tok):
        kok = t[:6] if len(t) >= 7 else t
        if t in alt_belge:
            eslesen += 1.0
        elif kok in alt_belge:
            eslesen += 0.65
    return min(0.32, (eslesen / max(1, len(set(sorgu_tok)))) * (0.30 / max(0.85, uzunluk_norm)))


def db_temsilci_skor(ilac_adi: str, info: dict) -> tuple:
    return (
        1 if info.get("has_etkilesim") else 0,
        1 if info.get("etken_madde") and info["etken_madde"] != "belirtilmemiş" else 0,
        -len(ilac_adi),
        tarih_sirasi(info.get("onay_tarihi_kt", "")),
    )


def katalog_satir_skoru(row: dict, db_etken_keys: set[str], db_kok_keys: set[str]) -> tuple:
    tam_norm = norm_key(row.get("tam_adi", ""))
    ek = row.get("etken_key", "")
    kk = row.get("kok_etken_key", "")
    bilesen_sayisi = ek.count("+") + 1 if ek else 99
    return (
        2 if ek in db_etken_keys else (1 if kk and kk in db_kok_keys else 0),
        -bilesen_sayisi,
        1 if any(k in tam_norm for k in ORAL_KATALOG_KELIMELERI) else 0,
        tarih_sirasi(row.get("onay_tarihi_kt", "")),
    )


def _chroma_metadatalari_sayfali_yukle(collection, batch_size: int = 5000) -> list[dict]:
    tum_meta: list[dict] = []
    offset = 0
    while True:
        batch = collection.get(limit=batch_size, offset=offset, include=["metadatas"]).get("metadatas") or []
        if not batch:
            break
        tum_meta.extend(batch)
        if len(batch) < batch_size:
            break
        offset += len(batch)
    return tum_meta


def _prospektus_json_oku() -> list[dict]:
    """Önce .json, yoksa GitHub/Bulut için sıkıştırılmış .json.gz dosyasını okur."""
    if PROCESSED_JSON.exists():
        return json.loads(PROCESSED_JSON.read_text(encoding="utf-8"))
    if PROCESSED_JSON_GZ.exists():
        with gzip.open(PROCESSED_JSON_GZ, "rt", encoding="utf-8") as f:
            return json.load(f)
    return []


def _ilac_bilgi_yukle(collection) -> dict[str, dict]:
    ilac_bilgi: dict[str, dict] = {}
    try:
        kayitlar = _prospektus_json_oku()
        for row in kayitlar:
            ad = str(row.get("ilac_adi") or "").strip()
            if not ad or ad in ilac_bilgi:
                continue
            etken = etken_temizle(row.get("etken_madde", "belirtilmemiş"))
            ek = etken_key_olustur(etken) or str(row.get("etken_key") or "")
            kk = kok_etken_key_olustur(etken)
            bolumler = row.get("bolumler") or {}
            siniflar = farmakolojik_siniflar_bul(etken)
            ilac_bilgi[ad] = {
                "ilac_adi": ad,
                "gorunum_adi": gorunum_ad(ad),
                "tam_adi": row.get("tam_adi", ad),
                "etken_madde": etken,
                "etken_key": ek,
                "kok_etken_key": kk,
                "siniflar": siniflar,
                "firma": row.get("firma", ""),
                "onay_tarihi_kt": row.get("onay_tarihi_kt", ""),
                "kt_url": row.get("kt_url", ""),
                "norm_arama": f"{norm_key(ad)} {norm_key(etken)}",
                "has_etkilesim": "ilac_etkilesimleri" in bolumler,
            }
        if ilac_bilgi:
            return ilac_bilgi
    except Exception:
        ilac_bilgi.clear()

    if collection is None:
        return ilac_bilgi

    tum_meta = _chroma_metadatalari_sayfali_yukle(collection)
    has_etkilesim_set = set()
    for m in tum_meta:
        if not m or not m.get("ilac_adi"):
            continue
        ad = m["ilac_adi"]
        if m.get("bolum") == "ilac_etkilesimleri":
            has_etkilesim_set.add(ad)
        if ad not in ilac_bilgi:
            etken = etken_temizle(m.get("etken_madde", "belirtilmemiş"))
            ek = etken_key_olustur(etken) or m.get("etken_key", "")
            kk = kok_etken_key_olustur(etken)
            ilac_bilgi[ad] = {
                "ilac_adi": ad,
                "gorunum_adi": gorunum_ad(ad),
                "tam_adi": m.get("tam_adi", ad),
                "etken_madde": etken,
                "etken_key": ek,
                "kok_etken_key": kk,
                "siniflar": farmakolojik_siniflar_bul(etken),
                "firma": m.get("firma", ""),
                "onay_tarihi_kt": m.get("onay_tarihi_kt", ""),
                "kt_url": m.get("kt_url", ""),
                "norm_arama": f"{norm_key(ad)} {norm_key(etken)}",
                "has_etkilesim": False,
            }
    for ad in has_etkilesim_set:
        if ad in ilac_bilgi:
            ilac_bilgi[ad]["has_etkilesim"] = True
    return ilac_bilgi


def aday_varyantlar(norm_kelime: str, kesme_var: bool) -> list[str]:
    sonuc = [norm_kelime]
    if kesme_var or len(norm_kelime) < 6 or norm_kelime in YOK_SAYILAN_NORM:
        return sonuc
    for ek in TURKCE_EK_COKLU:
        if norm_kelime.endswith(ek):
            kok = norm_kelime[: -len(ek)]
            if len(kok) >= 4 and kok not in YOK_SAYILAN_NORM:
                sonuc.append(kok)
    for ek in TURKCE_EK_TEKLI:
        if norm_kelime.endswith(ek):
            kok = norm_kelime[: -len(ek)]
            if len(kok) >= 5 and kok not in YOK_SAYILAN_NORM:
                sonuc.append(kok)
    return list(dict.fromkeys(sonuc))


class ClinicalRAGEngine:
    """Tüm veri kaynakları, arama, sınıf eşleştirme ve BERTurk risk motorunu yönetir."""

    def __init__(self, force_light_mode: bool | None = None) -> None:
        if force_light_mode is None:
            force_light_mode = os.getenv("FORCE_LIGHT_MODE", "0") == "1"

        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if (torch is not None and not force_light_mode)
            else None
        )
        self.collection = None
        self.vector_mode = False

        if not force_light_mode and chromadb is not None and SentenceTransformerEmbeddingFunction is not None and CHROMA_DIR.exists():
            try:
                embed_device = "cuda" if (self.device is not None and self.device.type == "cuda") else "cpu"
                client = chromadb.PersistentClient(path=str(CHROMA_DIR))
                embed_fn = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL, device=embed_device)
                self.collection = client.get_collection(name=COLLECTION_NAME, embedding_function=embed_fn)
                self.vector_mode = True
            except Exception:
                self.collection = None
                self.vector_mode = False

        self.ilac_bilgi = _ilac_bilgi_yukle(self.collection)
        self.ilac_listesi = sorted(self.ilac_bilgi.keys(), key=lambda x: norm_key(gorunum_ad(x)))
        self.ilac_etken_map = {ad: info["etken_madde"] for ad, info in self.ilac_bilgi.items()}

        db_token_gruplari: dict[str, list[str]] = defaultdict(list)
        db_by_etken_key: dict[str, list[str]] = defaultdict(list)
        db_by_kok_key: dict[str, list[str]] = defaultdict(list)
        etken_token_gruplari: dict[str, list[str]] = defaultdict(list)

        for ad, info in self.ilac_bilgi.items():
            marka_k = base_marka_norm(ad)
            if len(marka_k) >= 3 and marka_k not in YOK_SAYILAN_NORM and not marka_k.isdigit():
                db_token_gruplari[marka_k].append(ad)
            ek = info.get("etken_key", "")
            if ek:
                db_by_etken_key[ek].append(ad)
                if "+" not in ek:
                    etken_tok = re.sub(r"[^a-z0-9]+", " ", norm_key(info["etken_madde"])).strip()
                    if len(etken_tok) >= 5 and etken_tok not in YOK_SAYILAN_NORM:
                        etken_token_gruplari[etken_tok].append(ad)
            kk = info.get("kok_etken_key", "")
            if kk:
                db_by_kok_key[kk].append(ad)
                if "+" not in kk:
                    kok_tok = kk.replace("_", " ").strip()
                    if len(kok_tok) >= 5 and kok_tok not in YOK_SAYILAN_NORM:
                        etken_token_gruplari[kok_tok].append(ad)

        self.db_token_map = {
            k: max(v, key=lambda x: db_temsilci_skor(x, self.ilac_bilgi[x]))
            for k, v in db_token_gruplari.items()
        }
        self.db_by_etken_key = {
            k: sorted(v, key=lambda x: db_temsilci_skor(x, self.ilac_bilgi[x]), reverse=True)
            for k, v in db_by_etken_key.items()
        }
        self.db_by_kok_key = {
            k: sorted(v, key=lambda x: db_temsilci_skor(x, self.ilac_bilgi[x]), reverse=True)
            for k, v in db_by_kok_key.items()
        }
        self.etken_token_map = {
            k: max(v, key=lambda x: db_temsilci_skor(x, self.ilac_bilgi[x]))
            for k, v in etken_token_gruplari.items()
        }

        self.katalog_listesi = []
        self.catalog_token_map = {}
        if CATALOG_PATH.exists():
            ham_kat = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
            db_etken_keys = set(self.db_by_etken_key.keys())
            db_kok_keys = set(self.db_by_kok_key.keys())
            kat_adaylari = {}
            for row in ham_kat:
                ilac_kisa = ilac_yazi_duzelt(str(row.get("ilac_adi") or "").strip())
                tam_adi = str(row.get("tam_adi") or ilac_kisa).strip()
                etken = etken_temizle(str(row.get("etken_madde") or "belirtilmemiş"))
                ek = etken_key_olustur(etken) or str(row.get("etken_key") or "")
                kk = kok_etken_key_olustur(etken)
                marka_k = base_marka_norm(ilac_kisa)
                if not marka_k or len(marka_k) < 4 or marka_k in YOK_SAYILAN_NORM or marka_k.isdigit():
                    continue
                girdi = {
                    "ilac_adi": ilac_kisa,
                    "tam_adi": tam_adi,
                    "etken_madde": etken,
                    "etken_key": ek,
                    "kok_etken_key": kk,
                    "onay_tarihi_kt": str(row.get("onay_tarihi_kt") or ""),
                    "marka_key": marka_k,
                    "norm_arama": f"{norm_key(ilac_kisa)} {norm_key(etken)}",
                }
                eski = kat_adaylari.get(marka_k)
                if eski is None or katalog_satir_skoru(girdi, db_etken_keys, db_kok_keys) > katalog_satir_skoru(eski, db_etken_keys, db_kok_keys):
                    kat_adaylari[marka_k] = girdi
            self.catalog_token_map = kat_adaylari
            self.katalog_listesi = sorted(kat_adaylari.values(), key=lambda x: x["marka_key"])

        # Bulanık eşleştirme için tek-kelimelik marka havuzları (uzunluk >= 5)
        self._fuzzy_db_keys = [k for k in self.db_token_map if " " not in k and len(k) >= 5]
        self._fuzzy_cat_keys = [
            k for k in self.catalog_token_map
            if " " not in k and len(k) >= 5 and k not in self.db_token_map
            and (self.catalog_token_map[k]["etken_key"] in self.db_by_etken_key or self.catalog_token_map[k]["kok_etken_key"] in self.db_by_kok_key)
        ]

        self.cls_tok = None
        self.classifier = None
        self.berturk_mode = False
        if (
            not force_light_mode
            and torch is not None
            and AutoTokenizer is not None
            and AutoModelForSequenceClassification is not None
            and CLASSIFIER_DIR.exists()
            and (CLASSIFIER_DIR / "config.json").exists()
        ):
            try:
                self.cls_tok = AutoTokenizer.from_pretrained(str(CLASSIFIER_DIR))
                self.classifier = AutoModelForSequenceClassification.from_pretrained(str(CLASSIFIER_DIR)).to(self.device)
                self.classifier.eval()
                self.berturk_mode = True
            except Exception:
                self.cls_tok = None
                self.classifier = None
                self.berturk_mode = False

        self._prosp_bolum_cache: dict[str, dict[str, str]] | None = None
        self._raw_catalog_cache: list[dict] | None = None
        self._hafif_chunk_cache: dict[str, list[tuple[str, str]]] = {}

    def _bolum_haritasi_al(self) -> dict[str, dict[str, str]]:
        if self._prosp_bolum_cache is None:
            harita: dict[str, dict[str, str]] = {}
            try:
                for row in _prospektus_json_oku():
                    ad = str(row.get("ilac_adi") or "").strip()
                    if ad:
                        harita[ad] = row.get("bolumler") or {}
            except Exception:
                pass
            self._prosp_bolum_cache = harita
        return self._prosp_bolum_cache

    @staticmethod
    def _metin_parcala_hafif(metin: str, max_len: int = 750) -> list[str]:
        temiz = re.sub(r"\s+", " ", metin or "").strip()
        if not temiz:
            return []
        if len(temiz) <= max_len:
            return [temiz]
        cumleler = [c.strip() for c in re.split(r"(?<=[.!?])\s+", temiz) if c.strip()]
        parcalar, tampon, uzunluk = [], [], 0
        for c in cumleler:
            if uzunluk + len(c) + 1 > max_len and tampon:
                parcalar.append(" ".join(tampon))
                son = tampon[-1]
                tampon = [son] if len(son) <= 180 else []
                uzunluk = len(tampon[0]) if tampon else 0
            tampon.append(c)
            uzunluk += len(c) + 1
        if tampon:
            parcalar.append(" ".join(tampon))
        return parcalar

    def _sorgula_ilac(self, ilac_adi: str, sorgu: str, n_results: int = 7, bolum: str | None = None) -> dict:
        """Yerelde ChromaDB vektör araması, bulutta bellek-içi BM25/anahtar kelime araması yapar."""
        if self.collection is not None:
            where = {"$and": [{"ilac_adi": ilac_adi}, {"bolum": bolum}]} if bolum else {"ilac_adi": ilac_adi}
            return self.collection.query(query_texts=[sorgu], n_results=n_results, where=where)

        if ilac_adi not in self._hafif_chunk_cache:
            bolumler = self._bolum_haritasi_al().get(ilac_adi, {})
            parca_listesi = []
            for b_key, b_metin in bolumler.items():
                for p in self._metin_parcala_hafif(b_metin):
                    parca_listesi.append((b_key, p))
            self._hafif_chunk_cache[ilac_adi] = parca_listesi

        info = self.ilac_bilgi.get(ilac_adi, {})
        adaylar = [
            (b_key, p)
            for b_key, p in self._hafif_chunk_cache[ilac_adi]
            if (bolum is None or b_key == bolum)
        ]
        skorlu = []
        for b_key, p in adaylar:
            lex = _lexical_bm25_benzeri_skor(sorgu, p)
            dist = max(0.05, 0.72 - lex * 1.8)
            skorlu.append((dist, b_key, p))
        skorlu.sort(key=lambda x: x[0])
        top = skorlu[:n_results]

        return {
            "documents": [[f"{ilac_adi} ({info.get('etken_madde', '')}) - {b}\n{p}" for _, b, p in top]],
            "metadatas": [
                [
                    {
                        "ilac_adi": ilac_adi,
                        "bolum": b,
                        "kt_url": info.get("kt_url", ""),
                        "onay_tarihi_kt": info.get("onay_tarihi_kt", ""),
                    }
                    for _, b, _ in top
                ]
            ],
            "distances": [[d for d, _, _ in top]],
        }

    def _ham_katalog_al(self) -> list[dict]:
        if self._raw_catalog_cache is None:
            if CATALOG_PATH.exists():
                try:
                    self._raw_catalog_cache = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
                except Exception:
                    self._raw_catalog_cache = []
            else:
                self._raw_catalog_cache = []
        return self._raw_catalog_cache

    @staticmethod
    def _metin_ozetle(metin: str, max_karakter: int = 480) -> str:
        temiz = re.sub(r"\s+", " ", (metin or "")).strip()
        if not temiz:
            return "Prospektüste ayrı bölüm bulunamadı."
        if len(temiz) <= max_karakter:
            return temiz
        kesim = temiz.rfind(". ", int(max_karakter * 0.55), max_karakter)
        if kesim != -1:
            return temiz[: kesim + 1]
        return temiz[:max_karakter].rstrip(" ,;:-") + "…"

    @staticmethod
    def _gebelik_emzirme_cikar(dikkat_metni: str) -> str:
        if not dikkat_metni:
            return "Prospektüste ayrı gebelik/emzirme bilgisi bulunamadı."
        secilen = []
        for cumle in re.split(r"(?<=[.!?])\s+|\n+", dikkat_metni):
            c = cumle.strip()
            if len(c) < 25:
                continue
            ac = norm_key(c)
            if any(k in ac for k in ("hamile", "gebe", "emzir", "anne sutu", "ucuncu uc aylik", "son 3 ay")):
                if "doktorunuza veya eczaciniza danisiniz" in ac and len(c) < 75:
                    continue
                secilen.append(c)
            if len(" ".join(secilen)) >= 420:
                break
        if not secilen:
            return "Prospektüsteki genel uyarılar bölümünde özel ifade yakalanamadı; doktor/eczacıya danışınız."
        return ClinicalRAGEngine._metin_ozetle(" ".join(secilen), 460)

    def muadilleri_bul(self, ilac_adi: str) -> dict:
        """Seçili ilacın TİTCK kataloğundaki tüm birebir ve tuz-eşdeğeri muadil markalarını döndürür."""
        info = self.ilac_bilgi.get(ilac_adi)
        if not info:
            return {"birebir": [], "tuz_esdegerleri": []}

        hedef_ek = info.get("etken_key", "")
        hedef_kk = info.get("kok_etken_key", "")
        hedef_bilesen = hedef_ek.count("+") if hedef_ek else 0

        birebir_map: dict[str, dict] = {}
        tuz_map: dict[str, dict] = {}

        for row in self._ham_katalog_al():
            marka = ilac_yazi_duzelt(str(row.get("ilac_adi") or "").strip())
            if not marka:
                continue
            marka_k = base_marka_norm(marka)
            if not marka_k or len(marka_k) < 3:
                continue
            etken = etken_temizle(str(row.get("etken_madde") or ""))
            ek = etken_key_olustur(etken) or str(row.get("etken_key") or "")
            kk = kok_etken_key_olustur(etken)

            kayit = {
                "marka": marka,
                "tam_adi": str(row.get("tam_adi") or marka).strip(),
                "etken_madde": etken,
                "firma": str(row.get("firma") or "").strip(),
                "onay_tarihi_kt": str(row.get("onay_tarihi_kt") or "").strip(),
                "kt_url": str(row.get("kt_url") or "").strip(),
            }

            if hedef_ek and ek == hedef_ek:
                eski = birebir_map.get(marka_k)
                if eski is None or tarih_sirasi(kayit["onay_tarihi_kt"]) > tarih_sirasi(eski["onay_tarihi_kt"]):
                    birebir_map[marka_k] = kayit
            elif hedef_kk and kk == hedef_kk and ek.count("+") == hedef_bilesen:
                if marka_k not in birebir_map:
                    eski = tuz_map.get(marka_k)
                    if eski is None or tarih_sirasi(kayit["onay_tarihi_kt"]) > tarih_sirasi(eski["onay_tarihi_kt"]):
                        tuz_map[marka_k] = kayit

        # Birebir eşleşen markaları tuz listesinden çıkar
        for mk in list(tuz_map.keys()):
            if mk in birebir_map:
                tuz_map.pop(mk, None)

        return {
            "birebir": sorted(birebir_map.values(), key=lambda x: norm_key(x["marka"])),
            "tuz_esdegerleri": sorted(tuz_map.values(), key=lambda x: norm_key(x["marka"])),
        }

    def ilaclari_karsilastir(self, ilac_a: str, ilac_b: str) -> dict:
        """İki ilacı resmi TİTCK KT bölümleri, farmakolojik sınıf ve birlikte kullanım riskiyle yan yana kıyaslar."""
        bolum_map = self._bolum_haritasi_al()

        def _kart(ad: str) -> dict:
            info = self.ilac_bilgi.get(ad, {})
            bolumler = bolum_map.get(ad, {})
            sinif_adlari = [FARMAKOLOJIK_SINIFLAR[s]["ad"] for s in info.get("siniflar", []) if s in FARMAKOLOJIK_SINIFLAR]
            return {
                "ilac_adi": ad,
                "gorunum_adi": gorunum_ad(ad),
                "tam_adi": info.get("tam_adi", ad),
                "etken_madde": info.get("etken_madde", "belirtilmemiş"),
                "etken_key": info.get("etken_key", ""),
                "kok_etken_key": info.get("kok_etken_key", ""),
                "siniflar": sinif_adlari,
                "sinif_kodlari": info.get("siniflar", []),
                "firma": info.get("firma", ""),
                "onay_tarihi_kt": info.get("onay_tarihi_kt", ""),
                "kt_url": info.get("kt_url", ""),
                "nedir": self._metin_ozetle(bolumler.get("nedir_ne_icin_kullanilir", ""), 460),
                "nasil_kullanilir": self._metin_ozetle(bolumler.get("nasil_kullanilir", ""), 460),
                "gebelik_emzirme": self._gebelik_emzirme_cikar(bolumler.get("dikkat_edilmesi_gerekenler", "")),
                "yan_etkiler": self._metin_ozetle(bolumler.get("olasi_yan_etkiler", ""), 460),
                "saklanmasi": self._metin_ozetle(bolumler.get("saklanmasi", ""), 260),
            }

        kart_a = _kart(ilac_a)
        kart_b = _kart(ilac_b)
        ortak_siniflar = [
            FARMAKOLOJIK_SINIFLAR[s]["ad"]
            for s in set(kart_a["sinif_kodlari"]).intersection(kart_b["sinif_kodlari"])
            if s in FARMAKOLOJIK_SINIFLAR
        ]
        ayni_etken = bool(kart_a["kok_etken_key"] and kart_a["kok_etken_key"] == kart_b["kok_etken_key"])
        etkilesim = self.coklu_etkilesim_analiz([ilac_a, ilac_b])[0] if ilac_a != ilac_b else None

        return {
            "a": kart_a,
            "b": kart_b,
            "ayni_etken": ayni_etken,
            "ortak_siniflar": ortak_siniflar,
            "etkilesim": etkilesim,
        }

    @staticmethod
    def _fonetik_norm(s: str) -> str:
        s = s.replace("ph", "f").replace("x", "ks").replace("q", "k").replace("w", "v").replace("c", "k").replace("y", "i")
        return s

    def _bulanik_aday_bul(self, kelime_norm: str) -> tuple[str | None, str | None, float]:
        """Yazım hatası olan tek kelimelik marka adını yüksek eşikle (ve Türkçe fonetik toleransla) bulur."""
        if len(kelime_norm) < 5 or kelime_norm in YOK_SAYILAN_NORM or kelime_norm.endswith(FIIL_EKLERI_NORM) or kelime_norm.isdigit():
            return None, None, 0.0

        min_ratio = 0.85 if len(kelime_norm) <= 6 else 0.82
        kelime_fon = self._fonetik_norm(kelime_norm)
        en_iyi = (None, None, 0.0)

        for havuz_tipi, havuz in (("db", self._fuzzy_db_keys), ("cat", self._fuzzy_cat_keys)):
            for aday in havuz:
                if abs(len(aday) - len(kelime_norm)) > 2:
                    continue
                aday_fon = self._fonetik_norm(aday)
                if aday_fon[0] != kelime_fon[0] and len(kelime_norm) <= 7:
                    continue
                oran = max(
                    difflib.SequenceMatcher(None, kelime_norm, aday).ratio(),
                    difflib.SequenceMatcher(None, kelime_fon, aday_fon).ratio() - 0.01,
                )
                if oran >= min_ratio and oran > en_iyi[2]:
                    en_iyi = (havuz_tipi, aday, oran)
            if en_iyi[0] == "db" and en_iyi[2] >= 0.86:
                break
        return en_iyi

    def _katalogdan_db_coz(self, kat: dict) -> tuple[str | None, str]:
        ek = kat.get("etken_key", "")
        kk = kat.get("kok_etken_key", "")
        if ek and ek in self.db_by_etken_key:
            return self.db_by_etken_key[ek][0], "birebir"
        if kk and kk in self.db_by_kok_key:
            for aday_db in self.db_by_kok_key[kk]:
                if self.ilac_bilgi[aday_db]["etken_key"].count("+") == ek.count("+"):
                    return aday_db, "tuz_esdegeri"
        return None, ""

    def ilaclari_tespit_et(
        self,
        mesaj: str,
        onceki_ilaclar: list[str],
    ) -> tuple[list[str], list[str], dict[str, str], list[dict], list[dict], bool]:
        """Dönüş: (bulunanlar, eksikler, eksik_detay, esdegerler, yazim_duzeltmeleri, yeni_ikili_sorgu)."""
        ham_kelimeler = list(re.finditer(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9]+(?:['’][a-zA-ZçğıöşüÇĞİÖŞÜ]+)?", mesaj))
        tokenler = []
        for m in ham_kelimeler:
            raw = m.group(0)
            kesme_var = ("'" in raw) or ("’" in raw)
            kok_ham = raw.split("'")[0].split("’")[0]
            n = re.sub(r"[^a-z0-9]", "", norm_key(kok_ham))
            if n:
                tokenler.append({"raw": kok_ham, "norm": n, "kesme": kesme_var})

        tuketilen_indeksler = set()
        tuketilen_kelimeler = set()
        bulunanlar: list[str] = []
        eksikler: list[str] = []
        eksik_detay: dict[str, str] = {}
        esdeger_eslesmeler: list[dict] = []
        yazim_duzeltmeleri: list[dict] = []

        def kelime_eslesme_dene(n_boy: int, bas: int) -> bool:
            if any(idx in tuketilen_indeksler for idx in range(bas, bas + n_boy)):
                return False
            parca = tokenler[bas : bas + n_boy]
            son_varyantlar = aday_varyantlar(parca[-1]["norm"], parca[-1]["kesme"])
            if n_boy == 1:
                ilk = parca[0]["norm"]
                if ilk in YOK_SAYILAN_NORM or ilk.endswith(FIIL_EKLERI_NORM):
                    return False
                aday_ifadeler = son_varyantlar
            else:
                on_kisim = " ".join(x["norm"] for x in parca[:-1])
                aday_ifadeler = [f"{on_kisim} {v}" for v in son_varyantlar]

            orijinal_ifade = " ".join(x["raw"] for x in parca).strip()

            # 1) Doğrudan ChromaDB marka adı
            for aday in aday_ifadeler:
                if aday in self.db_token_map:
                    bulunanlar.append(self.db_token_map[aday])
                    tuketilen_indeksler.update(range(bas, bas + n_boy))
                    tuketilen_kelimeler.update(x["norm"] for x in parca)
                    tuketilen_kelimeler.update(aday.split())
                    return True

            # 2) Tek etken maddeli ilaç adı
            for aday in aday_ifadeler:
                if aday in self.etken_token_map:
                    bulunanlar.append(self.etken_token_map[aday])
                    tuketilen_indeksler.update(range(bas, bas + n_boy))
                    tuketilen_kelimeler.update(x["norm"] for x in parca)
                    tuketilen_kelimeler.update(aday.split())
                    return True

            # 3) TİTCK 15.973 satırlık katalog (birebir + tuz-normalize)
            for aday in aday_ifadeler:
                if aday in self.catalog_token_map:
                    kat = self.catalog_token_map[aday]
                    eslesen_db, tip = self._katalogdan_db_coz(kat)
                    if eslesen_db:
                        bulunanlar.append(eslesen_db)
                        if base_marka_norm(eslesen_db) != kat["marka_key"]:
                            esdeger_eslesmeler.append({
                                "sorulan": kat["ilac_adi"],
                                "eslesen": eslesen_db,
                                "etken": kat["etken_madde"],
                                "tip": tip,
                            })
                    else:
                        gosterim = kat["ilac_adi"] or orijinal_ifade.title()
                        eksikler.append(gosterim)
                        eksik_detay[gosterim] = kat.get("etken_madde", "belirtilmemiş")
                    tuketilen_indeksler.update(range(bas, bas + n_boy))
                    tuketilen_kelimeler.update(x["norm"] for x in parca)
                    tuketilen_kelimeler.update(aday.split())
                    return True

            # 4) Katalogdan çıkmış yaygın eski markalar (Coumadin vb.)
            for aday in aday_ifadeler:
                if aday in YAYGIN_ESKI_MARKALAR:
                    gosterim_ad, kok_etken = YAYGIN_ESKI_MARKALAR[aday]
                    eslesen_db = (
                        self.db_by_etken_key.get(kok_etken, [None])[0]
                        or self.db_by_kok_key.get(kok_etken, [None])[0]
                        or self.etken_token_map.get(kok_etken)
                    )
                    if eslesen_db:
                        bulunanlar.append(eslesen_db)
                        esdeger_eslesmeler.append({
                            "sorulan": gosterim_ad,
                            "eslesen": eslesen_db,
                            "etken": self.ilac_bilgi[eslesen_db]["etken_madde"],
                            "tip": "eski_marka",
                        })
                        tuketilen_indeksler.update(range(bas, bas + n_boy))
                        tuketilen_kelimeler.update(x["norm"] for x in parca)
                        tuketilen_kelimeler.update(aday.split())
                        return True
            return False

        # Kesin eşleşmeler (3 -> 2 -> 1 kelime)
        for n_boy in (3, 2, 1):
            if len(tokenler) < n_boy:
                continue
            for bas in range(len(tokenler) - n_boy + 1):
                kelime_eslesme_dene(n_boy, bas)

        # 5) Yazım hatası toleransı (Fuzzy matching) — yalnızca tüketilmemiş tek kelimeler için
        for idx, tok in enumerate(tokenler):
            if idx in tuketilen_indeksler:
                continue
            for varyant in aday_varyantlar(tok["norm"], tok["kesme"]):
                havuz_tipi, aday_key, oran = self._bulanik_aday_bul(varyant)
                if not aday_key:
                    continue
                if havuz_tipi == "db":
                    db_ad = self.db_token_map[aday_key]
                    bulunanlar.append(db_ad)
                    yazim_duzeltmeleri.append({
                        "yazilan": tok["raw"],
                        "algilanan": gorunum_ad(db_ad),
                        "benzerlik": round(oran, 2),
                    })
                else:
                    kat = self.catalog_token_map[aday_key]
                    eslesen_db, tip = self._katalogdan_db_coz(kat)
                    if eslesen_db:
                        bulunanlar.append(eslesen_db)
                        yazim_duzeltmeleri.append({
                            "yazilan": tok["raw"],
                            "algilanan": kat["ilac_adi"],
                            "benzerlik": round(oran, 2),
                        })
                        if base_marka_norm(eslesen_db) != kat["marka_key"]:
                            esdeger_eslesmeler.append({
                                "sorulan": kat["ilac_adi"],
                                "eslesen": eslesen_db,
                                "etken": kat["etken_madde"],
                                "tip": tip,
                            })
                tuketilen_indeksler.add(idx)
                tuketilen_kelimeler.add(tok["norm"])
                break

        # Katalogda dahi olmayan uydurma/yeni ilaç adları için güvenlik yakalayıcısı
        alt_norm = norm_key(mesaj)
        for m in re.finditer(
            r"([a-z0-9]+)(?:['’][a-z]+)?\s+(?:ile|ve|veya|\+)\s+([a-z0-9]+)(?:['’][a-z]+)?",
            alt_norm,
        ):
            for aday in (m.group(1), m.group(2)):
                if (
                    len(aday) < 4
                    or aday in tuketilen_kelimeler
                    or aday in YOK_SAYILAN_NORM
                    or aday.endswith(FIIL_EKLERI_NORM)
                    or aday.isdigit()
                ):
                    continue
                aday_var = aday_varyantlar(aday, False)
                if any(v in self.db_token_map or v in self.etken_token_map or v in self.catalog_token_map for v in aday_var):
                    continue
                eksikler.append(aday.title())

        bulunanlar = list(dict.fromkeys(bulunanlar))
        eksikler = list(dict.fromkeys(eksikler))
        gorulen_es = set()
        temiz_esdeger = []
        for e in esdeger_eslesmeler:
            anahtar = (norm_key(e["sorulan"]), e["eslesen"])
            if anahtar not in gorulen_es:
                gorulen_es.add(anahtar)
                temiz_esdeger.append(e)

        gecerli_oncekiler = [x for x in onceki_ilaclar if x in self.ilac_bilgi]
        yeni_ikili_sorgu = (len(bulunanlar) + len(eksikler)) >= 2
        if yeni_ikili_sorgu:
            return bulunanlar, eksikler, eksik_detay, temiz_esdeger, yazim_duzeltmeleri, True
        if bulunanlar:
            if etkilesim_sorusu_mu(mesaj) and gecerli_oncekiler:
                return list(dict.fromkeys(gecerli_oncekiler + bulunanlar)), eksikler, eksik_detay, temiz_esdeger, yazim_duzeltmeleri, False
            return bulunanlar, eksikler, eksik_detay, temiz_esdeger, yazim_duzeltmeleri, False
        if eksikler:
            return [], eksikler, eksik_detay, [], yazim_duzeltmeleri, True
        return gecerli_oncekiler, [], {}, [], [], False

    def kaynak_getir(
        self,
        soru: str,
        aktif_ilaclar: list[str],
        eksik_ilaclar: list[str],
        hasta_profili: list[str] | None = None,
    ) -> list[dict]:
        """Soru niyeti + farmakolojik sınıf köprüsü + hibrit (dense + lexical) sıralama ile kaynak çeker."""
        if not aktif_ilaclar:
            return []

        profil_ek = " ".join(HASTA_PROFIL_ETIKETLERI[p][1] for p in (hasta_profili or []) if p in HASTA_PROFIL_ETIKETLERI)
        coklu_veya_etkilesim = len(aktif_ilaclar) >= 2 or (
            (etkilesim_sorusu_mu(soru) or " ile " in norm_key(soru)) and bool(eksik_ilaclar)
        )

        if coklu_veya_etkilesim:
            secilenler = []
            ilac_basi_limit = 3 if len(aktif_ilaclar) == 1 else 2
            for ilac in aktif_ilaclar:
                digerleri = [x for x in aktif_ilaclar if x != ilac]
                diger_bilgi = []
                diger_sinif_terimleri = []
                for d in digerleri:
                    d_info = self.ilac_bilgi.get(d, {})
                    sinif_t = sinif_etkilesim_terimleri(d_info.get("siniflar", []))
                    diger_sinif_terimleri.extend(sinif_t)
                    diger_bilgi.append(f"{gorunum_ad(d)} ({d_info.get('etken_madde', '')}) {' '.join(sinif_t[:4])}")

                sorgu = f"{gorunum_ad(ilac)} diğer ilaçlar ile birlikte kullanımı etkileşim {' '.join(diger_bilgi)} {profil_ek}".strip()
                res = self._sorgula_ilac(ilac, sorgu, n_results=7)
                havuz = []
                gorulen = set()

                def parcayi_ekle(doc_list, meta_list, dist_list):
                    for doc, meta, dist in zip(doc_list, meta_list, dist_list):
                        saf = doc.split("\n", 1)[1] if "\n" in doc else doc
                        anahtar = (meta.get("ilac_adi", ilac), meta.get("bolum", ""), saf[:120])
                        if anahtar in gorulen:
                            continue
                        gorulen.add(anahtar)

                        alt_saf = norm_key(saf)
                        skor = (1.0 - dist) + _lexical_bm25_benzeri_skor(sorgu, saf)
                        if meta.get("bolum") == "ilac_etkilesimleri":
                            skor += 0.24
                        if any(
                            p in alt_saf
                            for p in ("kullanilmis veya gelecekte", "su anda kullaniyorsaniz", "recetesiz alinan ilaclar dahil")
                        ):
                            skor -= 0.14

                        # Doğrudan diğer ilacın etken maddesi veya farmakolojik sınıf terimi geçiyorsa güçlü yükseltme
                        for d in digerleri:
                            d_etken = self.ilac_etken_map.get(d, "")
                            aday_terimler = re.findall(r"[a-z0-9]{5,}", f"{base_marka_norm(d)} {norm_key(d_etken)}")
                            if any(t in alt_saf for t in set(aday_terimler)):
                                skor += 0.30
                                break
                        if diger_sinif_terimleri and any(st in alt_saf for st in set(diger_sinif_terimleri)):
                            skor += 0.22

                        havuz.append({
                            "ilac": meta.get("ilac_adi", ilac),
                            "bolum": meta.get("bolum", "genel_bilgi"),
                            "metin": saf,
                            "skor": skor,
                            "kt_url": meta.get("kt_url", ""),
                            "onay_tarihi_kt": meta.get("onay_tarihi_kt", ""),
                        })

                if res.get("documents") and res["documents"][0]:
                    parcayi_ekle(res["documents"][0], res["metadatas"][0], res["distances"][0])

                if self.ilac_bilgi.get(ilac, {}).get("has_etkilesim"):
                    try:
                        res2 = self._sorgula_ilac(ilac, sorgu, n_results=4, bolum="ilac_etkilesimleri")
                        if res2.get("documents") and res2["documents"][0]:
                            parcayi_ekle(res2["documents"][0], res2["metadatas"][0], res2["distances"][0])
                    except Exception:
                        pass

                havuz.sort(key=lambda x: x["skor"], reverse=True)
                secilenler.extend(havuz[:ilac_basi_limit])

            secilenler.sort(key=lambda x: x["skor"], reverse=True)
            return secilenler[: max(4, min(6, len(aktif_ilaclar) * 2))]

        # Tek ilaçlı hibrit arama + bölüm niyeti yönlendirmesi + eşanlamlı genişletme
        hedef = aktif_ilaclar[0]
        etken = self.ilac_etken_map.get(hedef, "")
        niyete_gore_bolumler = soru_bolum_niyeti(soru)
        if hasta_profili and "dikkat_edilmesi_gerekenler" not in niyete_gore_bolumler:
            niyete_gore_bolumler.append("dikkat_edilmesi_gerekenler")

        alt_soru = norm_key(soru)
        yiyecek_sorusu = any(k in alt_soru for k in ("ac mi", "tok mu", "ac karnina", "tok karnina", "yemek", "yiyecek"))
        genis_soru = sorgu_genislet(soru)
        tam_sorgu = f"{genis_soru} {profil_ek} ({gorunum_ad(hedef)} - {etken})".strip()
        res = self._sorgula_ilac(hedef, tam_sorgu, n_results=8)

        havuz = []
        gorulen = set()

        def tek_ekle(doc_list, meta_list, dist_list):
            for doc, meta, dist in zip(doc_list, meta_list, dist_list):
                saf = doc.split("\n", 1)[1] if "\n" in doc else doc
                bolum = meta.get("bolum", "genel_bilgi")
                anahtar = (bolum, saf[:120])
                if anahtar in gorulen:
                    continue
                gorulen.add(anahtar)

                skor = (1.0 - dist) + _lexical_bm25_benzeri_skor(f"{genis_soru} {profil_ek}", saf)
                if niyete_gore_bolumler and bolum in niyete_gore_bolumler:
                    bolum_bonusu = 0.30 if not self.vector_mode else 0.20
                    skor += bolum_bonusu if bolum == niyete_gore_bolumler[0] else 0.14
                if yiyecek_sorusu:
                    alt_saf = norm_key(saf)
                    if any(w in alt_saf for w in ("yiyecek ve icecek", "besinler", "yemeklerden", "ac karnina", "tok karnina", "yemek baslangic")):
                        skor += 0.30

                havuz.append({
                    "ilac": meta.get("ilac_adi", hedef),
                    "bolum": bolum,
                    "metin": saf,
                    "skor": skor,
                    "kt_url": meta.get("kt_url", ""),
                    "onay_tarihi_kt": meta.get("onay_tarihi_kt", ""),
                })

        if res.get("documents") and res["documents"][0]:
            tek_ekle(res["documents"][0], res["metadatas"][0], res["distances"][0])

        # Hedef bölüm(ler) ilk sonuçlarda eksikse doğrudan ilgili bölümden aday çek
        for hedef_b in niyete_gore_bolumler[:2]:
            if not any(x["bolum"] == hedef_b for x in havuz[:3]):
                try:
                    b_sorgu = (
                        f"{gorunum_ad(hedef)} yiyecek ve içecek ile kullanılması besinler yemek aç tok"
                        if (yiyecek_sorusu and hedef_b == "dikkat_edilmesi_gerekenler")
                        else tam_sorgu
                    )
                    res_b = self._sorgula_ilac(hedef, b_sorgu, n_results=3, bolum=hedef_b)
                    if res_b.get("documents") and res_b["documents"][0]:
                        tek_ekle(res_b["documents"][0], res_b["metadatas"][0], res_b["distances"][0])
                except Exception:
                    pass

        havuz.sort(key=lambda x: x["skor"], reverse=True)
        return havuz[:4]

    def coklu_etkilesim_analiz(self, secili_ilaclar: list[str]) -> list[dict]:
        """2-6 ilaç arasındaki tüm ikili kombinasyonları sınıf + TİTCK KT pasajlarıyla analiz eder."""
        sonuclar = []
        for ilac_a, ilac_b in itertools.combinations(secili_ilaclar, 2):
            info_a = self.ilac_bilgi.get(ilac_a, {})
            info_b = self.ilac_bilgi.get(ilac_b, {})
            sinif_a = info_a.get("siniflar", [])
            sinif_b = info_b.get("siniflar", [])

            seviye = "bilgi"
            uyari_notlari = []

            # Aynı etken madde kontrolü
            if info_a.get("kok_etken_key") and info_a.get("kok_etken_key") == info_b.get("kok_etken_key"):
                seviye = "yuksek"
                uyari_notlari.append(
                    f"İki ilaç da aynı kök etken maddeyi ({info_a.get('etken_madde', '')}) içeriyor; çift doz riski vardır."
                )

            # Farmakolojik sınıf çifti kontrolü
            for sa in sinif_a:
                for sb in sinif_b:
                    cift = tuple(sorted((sa, sb)))
                    if cift in SINIF_CIFTI_ETKILESIMLERI:
                        c_sev, aciklama = SINIF_CIFTI_ETKILESIMLERI[cift]
                        if c_sev == "yuksek":
                            seviye = "yuksek"
                        elif c_sev == "dikkat" and seviye != "yuksek":
                            seviye = "dikkat"
                        if aciklama not in uyari_notlari:
                            uyari_notlari.append(aciklama)

            # TİTCK KT etkileşim pasajlarını her iki ilaç için çek
            kaynaklar = self.kaynak_getir(
                f"{gorunum_ad(ilac_a)} ile {gorunum_ad(ilac_b)} birlikte kullanılır mı?",
                [ilac_a, ilac_b],
                [],
            )

            # Prospektüste karşı ilacın etkeni veya sınıfı açıkça geçiyor mu?
            dogrudan_kanit = []
            for k in kaynaklar:
                alt_m = norm_key(k["metin"])
                karsi = ilac_b if k["ilac"] == ilac_a else ilac_a
                karsi_info = self.ilac_bilgi.get(karsi, {})
                karsi_etken_tok = re.findall(r"[a-z0-9]{5,}", norm_key(karsi_info.get("etken_madde", "")))
                karsi_sinif_tok = sinif_etkilesim_terimleri(karsi_info.get("siniflar", []))
                if any(t in alt_m for t in set(karsi_etken_tok)) or any(st in alt_m for st in set(karsi_sinif_tok)):
                    dogrudan_kanit.append(k)
                    if seviye == "bilgi":
                        if any(w in alt_m for w in ("onerilmez", "kullanmayiniz", "kanama", "ciddi", "kontrendike")):
                            seviye = "yuksek"
                        else:
                            seviye = "dikkat"

            sonuclar.append({
                "ilac_a": ilac_a,
                "ilac_b": ilac_b,
                "gorunum_a": gorunum_ad(ilac_a),
                "gorunum_b": gorunum_ad(ilac_b),
                "siniflar_a": [FARMAKOLOJIK_SINIFLAR[s]["ad"] for s in sinif_a if s in FARMAKOLOJIK_SINIFLAR],
                "siniflar_b": [FARMAKOLOJIK_SINIFLAR[s]["ad"] for s in sinif_b if s in FARMAKOLOJIK_SINIFLAR],
                "seviye": seviye,  # "yuksek" | "dikkat" | "bilgi"
                "notlar": uyari_notlari,
                "kanit_kaynaklar": (dogrudan_kanit or kaynaklar)[:2],
            })

        sira = {"yuksek": 0, "dikkat": 1, "bilgi": 2}
        sonuclar.sort(key=lambda x: sira.get(x["seviye"], 3))
        return sonuclar

    def klinik_risk_siniflandir(self, metin: str) -> tuple[str, float]:
        if self.classifier is not None and self.cls_tok is not None and torch is not None:
            inputs = self.cls_tok(metin, truncation=True, max_length=160, return_tensors="pt").to(self.device)
            with torch.no_grad():
                logits = self.classifier(**inputs).logits
                probs = torch.softmax(logits, dim=-1)[0]
            pred_id = int(torch.argmax(probs).item())
            return self.classifier.config.id2label[pred_id], float(probs[pred_id].item())

        # Bulut hafif mod (BERTurk dosyası olmadığında kural tabanlı klinik sınıflandırma)
        alt = norm_key(metin)
        if any(re.search(d, alt) for d in ACIL_KIRMIZI_BAYRAK_DESENLERI) or any(
            k in alt for k in ("derhal doktor", "acil servis", "hayati tehdit", "anafilak", "mide kanama")
        ):
            return "YUKSEK_RISK_ACIL", 0.85
        if any(k in alt for k in ("birlikte kullan", "etkiles", "beraber", "ayni anda", "alkol")):
            return "ILAC_ETKILESIMI", 0.80
        if any(k in alt for k in ("yan etki", "bulanti", "uyku yap", "bas donmesi", "ishal", "kabiz", "dokuntu")):
            return "YAN_ETKI_GENEL", 0.78
        return "BILGI_KULLANIM", 0.82

    def hibrit_risk_degerlendir(
        self,
        prompt: str,
        aktif_ilaclar: list[str],
        eksik_ilaclar: list[str],
        kaynaklar: list[dict],
        hasta_profili: list[str] | None = None,
    ) -> tuple[str, float] | None:
        if not kaynaklar:
            return None

        analiz_metni = f"{prompt} {kaynaklar[0]['metin'][:260]}"
        etiket, guven = self.klinik_risk_siniflandir(analiz_metni)

        alt_prompt = norm_key(prompt)

        # 1) Acil kırmızı bayrak belirtileri her zaman yüksek risktir
        if any(re.search(desen, alt_prompt) for desen in ACIL_KIRMIZI_BAYRAK_DESENLERI):
            return "YUKSEK_RISK_ACIL", max(guven, 0.90)

        # 2) Gebelik / emzirme: Yalnızca gebelik/emzirme geçen cümlelerde açık yasak varsa yüksek risk ver (Parol yanlış alarmını önler)
        gebe_sorusu = any(k in alt_prompt for k in ("hamile", "gebe", "emzir")) or any(
            p in (hasta_profili or []) for p in ("hamilelik", "emzirme")
        )
        if gebe_sorusu:
            ilgili_cumleler = []
            for k in kaynaklar[:3]:
                for cumle in re.split(r"(?<=[.!?])\s+", k["metin"]):
                    ac = norm_key(cumle)
                    if any(w in ac for w in ("hamile", "gebe", "emzir", "anne sutu", "ucuncu uc aylik", "son 3 ay")):
                        ilgili_cumleler.append(ac)
            gebe_metin = " ".join(ilgili_cumleler)
            if any(u in gebe_metin for u in ("kullanmayiniz", "kullanilmamalidir", "verilmemelidir", "kontrendike", "tavsiye edilmez")):
                return "YUKSEK_RISK_ACIL", max(guven, 0.80)
            elif etiket == "YUKSEK_RISK_ACIL" and guven < 0.70:
                return "BILGI_KULLANIM", max(guven, 0.55)

        # 3) İkili ilaç / eksik ilaçlı etkileşim sorguları
        eksik_etkilesim = bool(eksik_ilaclar) and (etkilesim_sorusu_mu(prompt) or " ile " in alt_prompt)
        if len(aktif_ilaclar) >= 2 or eksik_etkilesim:
            if etiket != "YUKSEK_RISK_ACIL" or guven < 0.80:
                return "ILAC_ETKILESIMI", max(guven, 0.75)

        # 4) Masum genel bilgi sorularında düşük güvenli kırmızı alarmı bastır
        masum_bilgi = any(
            k in alt_prompt
            for k in ("nedir", "ne icin", "ne ise yarar", "nasil saklan", "gunde kac", "ac mi tok mu", "nasil kullan")
        )
        if masum_bilgi and etiket == "YUKSEK_RISK_ACIL" and guven < 0.65:
            return "BILGI_KULLANIM", max(1.0 - guven, 0.55)

        return etiket, guven
