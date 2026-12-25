import importlib
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

import requests
import streamlit as st

try:
    import torch
except ImportError:
    torch = None

APP_DIR = Path(__file__).resolve().parent
BASE_DIR = APP_DIR.parent
for _p in (str(APP_DIR), str(BASE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import clinical_nlp  # noqa: E402
if not hasattr(clinical_nlp.ClinicalRAGEngine, "_sorgula_ilac"):
    clinical_nlp = importlib.reload(clinical_nlp)

from clinical_nlp import (  # noqa: E402
    FARMAKOLOJIK_SINIFLAR,
    HASTA_PROFIL_ETIKETLERI,
    ClinicalRAGEngine,
    etkilesim_sorusu_mu,
    gorunum_ad,
    norm_key,
)

LORA_DIR = BASE_DIR / "models" / "qwen_ilac_lora"
CHAT_HISTORY_PATH = BASE_DIR / "data" / "chat_history.json"
UI_PREFS_PATH = BASE_DIR / "data" / "ui_prefs.json"
BASE_LLM_ID = "Qwen/Qwen2.5-1.5B-Instruct"
OLLAMA_URL = "http://127.0.0.1:11434"

RISK_GORUNUM = {
    "ILAC_ETKILESIMI": ("İlaç Etkileşimi Kontrolü", "warning"),
    "YUKSEK_RISK_ACIL": ("Yüksek Klinik Risk / Dikkat", "error"),
    "YAN_ETKI_GENEL": ("Olası Yan Etki Bilgisi", "caption"),
    "BILGI_KULLANIM": ("Genel Kullanım Bilgisi", "caption"),
}

BOLUM_OKUNUR = {
    "nedir_ne_icin_kullanilir": "Nedir ve Ne İçin Kullanılır",
    "dikkat_edilmesi_gerekenler": "Dikkat Edilmesi Gerekenler",
    "ilac_etkilesimleri": "Diğer İlaçlarla Etkileşimler",
    "nasil_kullanilir": "Nasıl Kullanılır / Dozaj",
    "olasi_yan_etkiler": "Olası Yan Etkiler",
    "saklanmasi": "Saklama Koşulları",
    "genel_bilgi": "Genel Bilgi",
}

SISTEM_PROMPT = (
    "Sen Türkiye'deki hastalarla günlük, doğal ve anlaşılır Türkçe ile sohbet eden bir ilaç danışmanısın. "
    "Yalnızca sana verilen resmi TİTCK prospektüs kaynaklarına dayanarak yanıt ver; "
    "kaynakta yer almayan bir bilgiyi, etken maddeyi veya etkileşimi kesinlikle uydurma.\n"
    "Yanıt kuralları:\n"
    "1. İlk cümlede kullanıcının SON sorusuna doğrudan ve net cevap ver. Bir önceki yanıtını aynen tekrarlama; "
    "yeni sorudaki spesifik konuya (ör. aç/tok ve yemekle kullanım, tablet sayısı, yan etki, saklama) odaklan.\n"
    "2. Kullanıcı 'kaç tane' diye sorduğunda ilacın birim dozunu (ör. 500 mg tablet) ve günlük en yüksek sınırı "
    "anlaşılır şekilde birlikte açıkla; 'aç mı tok mu' diye sorduğunda prospektüsteki yiyecek ve içecek ile "
    "kullanım bilgisini doğrudan aktar (açıkça aç/tok yazmıyorsa bunu dürüstçe belirt).\n"
    "3. Ağır tıp terimleri kullanma; gerekiyorsa parantez içinde günlük karşılığını yaz "
    "(ör. kan sulandırıcı, ağrı kesici, mide koruyucu).\n"
    "4. Ham prospektüs metnini madde madde kopyalama; akıcı, kısa (3-5 cümle) "
    "ve anlaşılır bir dille nedenini somutlaştırarak açıkla (ör. mide tahrişi veya kanama riski).\n"
    "5. Eğer kullanıcı veritabanında olmayan bir jenerik marka sorduysa ve aynı etken maddeye sahip "
    "eşdeğer prospektüs verildiyse bunu tek bir doğal cümleyle açıkça belirt.\n"
    "6. Kullanıcının seçtiği hasta profili (ör. hamilelik, emzirme, mide hassasiyeti, kan sulandırıcı) "
    "verildiyse prospektüsteki ilgili uyarıyı mutlaka dikkate al.\n"
    "7. Önceki mesajlarda geçen başka ilaçları yeni soruya karıştırma.\n"
    "8. Cevabın sonunda tek cümleyle doktor veya eczacıya danışmayı kısaca hatırlat."
)

ORNEK_SORULAR = [
    ("Apranax + Coraspin", "Apranax ile Coraspin birlikte içilir mi?"),
    ("Parol günlük doz", "Parol günde en fazla kaç tane alınır?"),
    ("Augmentin aç/tok", "Augmentin aç mı tok mu içilir?"),
    ("Hamilelikte ağrı kesici", "Hamileliğimin son ayında Apranax içebilir miyim?"),
]

SPARKLE_SVG = """
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;">
  <defs>
    <linearGradient id="gemGrad" x1="2" y1="2" x2="22" y2="22" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#4285F4"/>
      <stop offset="45%" stop-color="#9B72CB"/>
      <stop offset="78%" stop-color="#D96570"/>
      <stop offset="100%" stop-color="#FABB05"/>
    </linearGradient>
  </defs>
  <path d="M12 2C12.7 7.6 16.4 11.3 22 12C16.4 12.7 12.7 16.4 12 22C11.3 16.4 7.6 12.7 2 12C7.6 11.3 11.3 7.6 12 2Z" fill="url(#gemGrad)"/>
</svg>
"""


def tema_css_olustur(tema: str) -> str:
    if tema == "acik":
        v = {
            "bg_main": "#ffffff",
            "bg_glow": "radial-gradient(ellipse 760px 480px at 50% 48%, rgba(79, 118, 246, 0.11) 0%, rgba(140, 114, 226, 0.05) 42%, rgba(255, 255, 255, 0) 75%)",
            "bg_sidebar": "#f5f7fb",
            "bg_surface": "#ffffff",
            "bg_pill": "#f0f3f9",
            "bg_pill_hover": "#e4eaf5",
            "bg_pill_active": "#e2ebfe",
            "bg_input": "#f3f6fc",
            "bg_user_msg": "#eef3fc",
            "border": "#e2e6ef",
            "border_strong": "#cfd6e4",
            "text_primary": "#1c1f26",
            "text_secondary": "#525866",
            "text_muted": "#727987",
            "accent": "#1a73e8",
            "card_high_bg": "#fef4f3",
            "card_high_border": "#d93025",
            "card_warn_bg": "#fffaf0",
            "card_warn_border": "#e37400",
            "card_ok_bg": "#f2fbf5",
            "card_ok_border": "#1e8e3e",
            "shadow": "0 4px 20px rgba(15, 23, 42, 0.07)",
        }
    else:
        v = {
            "bg_main": "#0e0f12",
            "bg_glow": "radial-gradient(ellipse 860px 520px at 50% 50%, rgba(38, 62, 152, 0.42) 0%, rgba(20, 31, 76, 0.22) 45%, rgba(14, 15, 18, 0) 76%)",
            "bg_sidebar": "#141517",
            "bg_surface": "#1a1b1f",
            "bg_pill": "#1f2024",
            "bg_pill_hover": "#282a30",
            "bg_pill_active": "#23262e",
            "bg_input": "#1d1e22",
            "bg_user_msg": "#1f222a",
            "border": "#272930",
            "border_strong": "#353842",
            "text_primary": "#eceff4",
            "text_secondary": "#c5cbd6",
            "text_muted": "#a2a9b8",
            "accent": "#8ab4f8",
            "card_high_bg": "#251718",
            "card_high_border": "#ea4335",
            "card_warn_bg": "#251f14",
            "card_warn_border": "#fbbc04",
            "card_ok_bg": "#15231a",
            "card_ok_border": "#34a853",
            "shadow": "0 8px 32px rgba(0, 0, 0, 0.45)",
        }

    return f"""
<style>
    :root {{
        --bg-main: {v['bg_main']};
        --bg-sidebar: {v['bg_sidebar']};
        --bg-surface: {v['bg_surface']};
        --bg-pill: {v['bg_pill']};
        --bg-pill-hover: {v['bg_pill_hover']};
        --bg-pill-active: {v['bg_pill_active']};
        --bg-input: {v['bg_input']};
        --bg-user-msg: {v['bg_user_msg']};
        --border: {v['border']};
        --border-strong: {v['border_strong']};
        --text-primary: {v['text_primary']};
        --text-secondary: {v['text_secondary']};
        --text-muted: {v['text_muted']};
        --accent: {v['accent']};
        --shadow: {v['shadow']};
    }}

    /* Ana tuval ve Gemini atmosferik parıltısı */
    html, body, [data-testid="stAppViewContainer"], .stApp {{
        background-color: var(--bg-main) !important;
        background-image: {v['bg_glow']} !important;
        background-attachment: fixed !important;
        color: var(--text-primary) !important;
        font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif !important;
    }}

    /* Streamlit üst/alt kromu ve Deploy düğmesini gizle */
    #MainMenu, footer, [data-testid="stDecoration"],
    .stDeployButton, [data-testid="stAppDeployButton"], [data-testid="stStatusWidget"] {{
        display: none !important;
    }}
    header[data-testid="stHeader"] {{
        background: transparent !important;
    }}
    header[data-testid="stHeader"] button {{
        color: var(--text-secondary) !important;
    }}

    .block-container {{
        padding-top: 1.6rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 780px !important;
    }}

    /* Genel tipografi renkleri */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    .stApp p, .stApp li, .stApp label, .stApp span,
    [data-testid="stMarkdownContainer"] {{
        color: var(--text-primary);
    }}
    .stApp [data-testid="stCaptionContainer"], .stApp small {{
        color: var(--text-muted) !important;
    }}
    .stApp a {{
        color: var(--accent) !important;
        text-decoration: none;
    }}
    .stApp a:hover {{
        text-decoration: underline;
    }}

    /* Sidebar (Gemini sol paneli) */
    section[data-testid="stSidebar"] {{
        background-color: var(--bg-sidebar) !important;
        border-right: 1px solid var(--border) !important;
    }}
    section[data-testid="stSidebar"] > div {{
        background-color: var(--bg-sidebar) !important;
        padding-top: 0.9rem !important;
    }}
    section[data-testid="stSidebar"] hr {{
        border-color: var(--border) !important;
        margin: 0.7rem 0 !important;
    }}

    .gemini-brand {{
        display: flex;
        align-items: center;
        gap: 0.55rem;
        padding: 0.25rem 0.45rem 0.85rem 0.45rem;
        font-size: 1.08rem;
        font-weight: 600;
        color: var(--text-primary);
        letter-spacing: -0.01em;
    }}
    .sidebar-section-label {{
        font-size: 0.73rem;
        font-weight: 600;
        color: var(--text-muted);
        letter-spacing: 0.03em;
        margin: 0.85rem 0 0.35rem 0.55rem;
    }}

    /* Sidebar düğmeleri (Streamlit 1.58 stBaseButton seçicileri dahil) */
    section[data-testid="stSidebar"] button[data-testid^="stBaseButton"],
    section[data-testid="stSidebar"] .stButton > button {{
        border-radius: 999px !important;
        border: 1px solid transparent !important;
        background-color: transparent !important;
        color: var(--text-secondary) !important;
        font-size: 0.86rem !important;
        font-weight: 400 !important;
        padding: 0.42rem 0.78rem !important;
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        text-align: left !important;
        min-height: 2.25rem !important;
        box-shadow: none !important;
        transition: background-color 0.15s ease, color 0.15s ease !important;
    }}
    section[data-testid="stSidebar"] button[data-testid^="stBaseButton"] > div,
    section[data-testid="stSidebar"] button[data-testid^="stBaseButton"] p {{
        width: 100% !important;
        text-align: left !important;
        color: inherit !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        margin: 0 !important;
    }}
    section[data-testid="stSidebar"] button[data-testid^="stBaseButton"]:hover,
    section[data-testid="stSidebar"] .stButton > button:hover {{
        background-color: var(--bg-pill-hover) !important;
        color: var(--text-primary) !important;
    }}
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"],
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
        background-color: var(--bg-pill) !important;
        color: var(--text-primary) !important;
        font-weight: 500 !important;
        border: 1px solid var(--border) !important;
    }}
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover,
    section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {{
        background-color: var(--bg-pill-hover) !important;
    }}
    /* Sidebar sohbet satırındaki küçük silme (✕) butonu */
    section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:last-child button {{
        padding: 0.25rem 0.25rem !important;
        min-height: 2.1rem !important;
        justify-content: center !important;
        text-align: center !important;
        color: var(--text-muted) !important;
        background-color: transparent !important;
        border: none !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:last-child button > div,
    section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:last-child button p {{
        text-align: center !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:last-child button:hover {{
        color: var(--text-primary) !important;
        background-color: var(--bg-pill-hover) !important;
    }}

    /* Sidebar expander'lar */
    section[data-testid="stSidebar"] [data-testid="stExpander"] {{
        background-color: transparent !important;
        border: none !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stExpander"] summary {{
        color: var(--text-secondary) !important;
        border-radius: 999px !important;
        padding: 0.42rem 0.72rem !important;
        font-size: 0.86rem !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {{
        background-color: var(--bg-pill-hover) !important;
        color: var(--text-primary) !important;
    }}

    /* Boş sohbet Gemini karşılama ekranı */
    .gemini-welcome-wrap {{
        margin-top: 16vh;
        text-align: center;
        margin-bottom: 1.5rem;
    }}
    .gemini-welcome-title {{
        font-size: 2.3rem;
        font-weight: 500;
        color: var(--text-primary);
        letter-spacing: -0.02em;
        margin: 0 0 0.45rem 0;
    }}
    .gemini-welcome-sub {{
        font-size: 0.92rem;
        color: var(--text-muted);
        margin: 0;
    }}

    /* Ortalanmış Gemini giriş kapsülü (boş sohbette — beyaz input kutusu tamamen şeffaf) */
    [data-testid="stForm"] {{
        background-color: var(--bg-input) !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: 999px !important;
        padding: 0.3rem 0.5rem 0.3rem 1.2rem !important;
        box-shadow: var(--shadow) !important;
    }}
    [data-testid="stForm"] [data-testid="stTextInput"],
    [data-testid="stForm"] [data-testid="stTextInput"] > div,
    [data-testid="stForm"] [data-testid="stTextInput"] > div > div,
    [data-testid="stForm"] [data-baseweb="input"],
    [data-testid="stForm"] [data-baseweb="base-input"] {{
        background-color: transparent !important;
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }}
    [data-testid="stForm"] input {{
        background-color: transparent !important;
        background: transparent !important;
        color: var(--text-primary) !important;
        caret-color: var(--text-primary) !important;
        font-size: 0.96rem !important;
        padding: 0.52rem 0.25rem !important;
    }}
    [data-testid="stForm"] input::placeholder {{
        color: var(--text-muted) !important;
        opacity: 1 !important;
    }}
    [data-testid="stFormSubmitButton"] > button,
    [data-testid="stFormSubmitButton"] button[data-testid^="stBaseButton"] {{
        border-radius: 999px !important;
        background-color: var(--bg-pill-hover) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border-strong) !important;
        min-height: 2.3rem !important;
        font-weight: 600 !important;
        padding: 0 0.9rem !important;
        box-shadow: none !important;
    }}
    [data-testid="stFormSubmitButton"] > button:hover,
    [data-testid="stFormSubmitButton"] button[data-testid^="stBaseButton"]:hover {{
        background-color: var(--accent) !important;
        color: #0e0f12 !important;
        border-color: var(--accent) !important;
    }}

    /* Ana alandaki tüm öneri çipleri ve normal butonlar (asla beyaz kalmaz) */
    [data-testid="stMainBlockContainer"] .stButton > button,
    [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-secondary"] {{
        border-radius: 999px !important;
        background-color: var(--bg-pill) !important;
        color: var(--text-secondary) !important;
        border: 1px solid var(--border) !important;
        font-size: 0.82rem !important;
        font-weight: 450 !important;
        padding: 0.42rem 0.85rem !important;
        min-height: 2.15rem !important;
        box-shadow: none !important;
        transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease !important;
    }}
    [data-testid="stMainBlockContainer"] .stButton > button p {{
        color: inherit !important;
        font-size: 0.82rem !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
    }}
    [data-testid="stMainBlockContainer"] .stButton > button:hover,
    [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-secondary"]:hover {{
        background-color: var(--bg-pill-hover) !important;
        color: var(--text-primary) !important;
        border-color: var(--border-strong) !important;
    }}

    /* Aktif sohbet mesaj balonları */
    [data-testid="stChatMessage"] {{
        background-color: transparent !important;
        border: none !important;
        padding: 0.65rem 0.4rem !important;
    }}
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {{
        background-color: var(--bg-user-msg) !important;
        border: 1px solid var(--border) !important;
        border-radius: 20px !important;
        padding: 0.85rem 1.15rem !important;
        margin-bottom: 0.5rem !important;
    }}

    /* Alt sabit sohbet giriş çubuğu (Streamlit 1.58 BaseWeb katmanları dahil) */
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] {{
        background: transparent !important;
        background-color: transparent !important;
    }}
    [data-testid="stChatInput"] {{
        background-color: var(--bg-input) !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: 999px !important;
        box-shadow: var(--shadow) !important;
        padding: 0.22rem 0.55rem 0.22rem 0.85rem !important;
    }}
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] [data-baseweb="textarea"],
    [data-testid="stChatInput"] [data-baseweb="base-input"],
    [data-testid="stChatInput"] [data-testid="stChatInputTextArea"] {{
        background-color: transparent !important;
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        color: var(--text-primary) !important;
        caret-color: var(--text-primary) !important;
    }}
    [data-testid="stChatInput"] textarea {{
        color: var(--text-primary) !important;
        background: transparent !important;
        background-color: transparent !important;
    }}
    [data-testid="stChatInput"] textarea::placeholder {{
        color: var(--text-muted) !important;
        opacity: 1 !important;
    }}
    [data-testid="stChatInputSubmitButton"],
    [data-testid="stChatInput"] button {{
        background-color: var(--bg-pill-hover) !important;
        color: var(--text-primary) !important;
        border-radius: 999px !important;
        border: 1px solid var(--border-strong) !important;
    }}
    [data-testid="stChatInputSubmitButton"]:hover,
    [data-testid="stChatInput"] button:hover {{
        background-color: var(--accent) !important;
        color: #0e0f12 !important;
        border-color: var(--accent) !important;
    }}
    /* Açılır menüler (Selectbox / Multiselect dropdown) koyu/açık uyumu */
    [data-baseweb="popover"] > div,
    [data-baseweb="menu"],
    ul[role="listbox"] {{
        background-color: var(--bg-surface) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border-strong) !important;
    }}
    li[role="option"] {{
        background-color: var(--bg-surface) !important;
        color: var(--text-primary) !important;
    }}
    li[role="option"]:hover,
    li[role="option"][aria-selected="true"] {{
        background-color: var(--bg-pill-hover) !important;
        color: var(--text-primary) !important;
    }}

    /* Form bileşenleri (Selectbox, Multiselect, TextInput, Expander — BaseWeb katmanı dahil) */
    [data-testid="stTextInput"] [data-baseweb="input"],
    [data-testid="stTextInput"] [data-baseweb="base-input"],
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stMultiSelect"] [data-baseweb="select"] > div {{
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border-strong) !important;
        color: var(--text-primary) !important;
        border-radius: 14px !important;
    }}
    [data-testid="stForm"] [data-testid="stTextInput"] [data-baseweb="input"],
    [data-testid="stForm"] [data-testid="stTextInput"] [data-baseweb="base-input"] {{
        background-color: transparent !important;
        border: none !important;
    }}
    [data-testid="stTextInput"] input {{
        background-color: transparent !important;
        color: var(--text-primary) !important;
    }}
    [data-testid="stTextInput"] input::placeholder,
    [data-testid="stMultiSelect"] input::placeholder,
    [data-testid="stSelectbox"] input::placeholder {{
        color: var(--text-muted) !important;
        opacity: 1 !important;
    }}
    [data-testid="stMultiSelect"] input,
    [data-testid="stSelectbox"] input,
    [data-testid="stMultiSelect"] [data-baseweb="select"] span,
    [data-testid="stSelectbox"] [data-baseweb="select"] span,
    [data-testid="stMultiSelect"] [data-baseweb="select"] > div > div,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div > div {{
        color: var(--text-secondary) !important;
    }}
    [data-testid="stMultiSelect"] [data-baseweb="tag"] {{
        background-color: var(--bg-pill-hover) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: 999px !important;
    }}
    [data-testid="stMultiSelect"] [data-baseweb="tag"] span {{
        color: var(--text-primary) !important;
    }}
    [data-testid="stMultiSelect"] svg,
    [data-testid="stSelectbox"] svg {{
        fill: var(--text-muted) !important;
        color: var(--text-muted) !important;
    }}
    [data-testid="stExpander"] {{
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border) !important;
        border-radius: 14px !important;
    }}
    [data-testid="stExpander"] summary {{
        color: var(--text-secondary) !important;
    }}
    [data-testid="stMetric"] {{
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border) !important;
        border-radius: 14px !important;
        padding: 0.8rem 1rem !important;
    }}
    [data-testid="stMetricValue"] {{
        color: var(--text-primary) !important;
    }}
    [data-testid="stMetricLabel"] {{
        color: var(--text-muted) !important;
    }}

    /* Etkileşim matrisi kartları */
    .matrix-card {{
        border-radius: 14px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.75rem;
        border: 1px solid var(--border);
        color: var(--text-primary);
    }}
    .matrix-yuksek {{
        border-left: 5px solid {v['card_high_border']};
        background-color: {v['card_high_bg']};
    }}
    .matrix-dikkat {{
        border-left: 5px solid {v['card_warn_border']};
        background-color: {v['card_warn_bg']};
    }}
    .matrix-bilgi {{
        border-left: 5px solid {v['card_ok_border']};
        background-color: {v['card_ok_bg']};
    }}

    /* Karşılaştırma ve muadil kartları */
    .cmp-card {{
        background-color: var(--bg-surface);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 0.95rem 1.05rem;
        margin-bottom: 0.75rem;
        height: 100%;
    }}
    .cmp-title {{
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--text-muted);
        margin-bottom: 0.4rem;
    }}
    .cmp-body {{
        font-size: 0.9rem;
        line-height: 1.5;
        color: var(--text-primary);
    }}
    .muadil-wrap {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-top: 0.45rem;
        margin-bottom: 0.6rem;
    }}
    .muadil-pill {{
        display: inline-block;
        padding: 0.25rem 0.68rem;
        border-radius: 999px;
        font-size: 0.8rem;
        background-color: var(--bg-pill);
        border: 1px solid var(--border);
        color: var(--text-secondary);
        text-decoration: none !important;
    }}
    .muadil-pill:hover {{
        background-color: var(--bg-pill-hover);
        color: var(--text-primary);
        border-color: var(--border-strong);
    }}

    /* Gemini tarzı alt tıbbi sorumluluk dipnotu */
    .gemini-disclaimer {{
        text-align: center;
        font-size: 0.74rem;
        color: var(--text-muted);
        opacity: 0.82;
        margin-top: 0.85rem;
        margin-bottom: 0.25rem;
        letter-spacing: 0.01em;
    }}
    .followup-label {{
        font-size: 0.74rem;
        color: var(--text-muted);
        margin: 0.55rem 0 0.3rem 0.2rem;
    }}

    /* Uyarı/Risk kutuları (st.warning, st.error, st.info, st.success) koyu/parlak uyumu */
    [data-testid="stAlert"] {{
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: 12px !important;
        color: var(--text-primary) !important;
    }}
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span,
    [data-testid="stAlert"] strong,
    [data-testid="stAlert"] div {{
        color: var(--text-primary) !important;
    }}
    [data-testid="stAlert"]:has(svg[aria-label="Warning"]),
    div[data-testid="stNotification"]:has(svg) {{
        background-color: {v['card_warn_bg']} !important;
        border-left: 4px solid {v['card_warn_border']} !important;
    }}
    [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {{
        background-color: {v['card_high_bg']} !important;
        border-left: 4px solid {v['card_high_border']} !important;
    }}
    [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {{
        background-color: {v['card_warn_bg']} !important;
        border-left: 4px solid {v['card_warn_border']} !important;
    }}
    [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {{
        background-color: {v['card_ok_bg']} !important;
        border-left: 4px solid {v['card_ok_border']} !important;
    }}

    /* Tema geçiş kapsülü */
    .theme-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        font-size: 0.78rem;
        color: var(--text-muted);
    }}
</style>
"""


def resolve_lora_path(root: Path) -> Path | None:
    if torch is None:
        return None
    if (root / "adapter_config.json").exists():
        return root
    nested = root / "qwen_ilac_lora"
    if (nested / "adapter_config.json").exists():
        return nested
    return None


def secret_al(anahtar: str) -> str:
    """Önce Streamlit Secrets, yoksa ortam değişkeni, yoksa oturumda girilen anahtarı okur."""
    try:
        if anahtar in st.secrets:
            val = str(st.secrets[anahtar]).strip()
            if val:
                return val
    except Exception:
        pass
    env_val = os.getenv(anahtar, "").strip()
    if env_val:
        return env_val
    return str(st.session_state.get(f"manual_{anahtar}", "")).strip()


@st.cache_data(ttl=120, show_spinner=False)
def ollama_modelleri_al() -> list[str]:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=0.35)
        r.raise_for_status()
        return sorted(m["name"] for m in r.json().get("models", []))
    except Exception:
        return []


def ollama_varsayilan_index(modeller: list[str]) -> int:
    for hedef in ("qwen2.5:7b", "qwen2.5:3b", "qwen", "llama"):
        idx = next((i for i, m in enumerate(modeller) if hedef in m.lower()), None)
        if idx is not None:
            return idx
    return 0


def tercih_yukle() -> dict:
    if UI_PREFS_PATH.exists():
        try:
            d = json.loads(UI_PREFS_PATH.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    return {"tema": "koyu"}


def tercih_kaydet(prefs: dict) -> None:
    try:
        UI_PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
        UI_PREFS_PATH.write_text(json.dumps(prefs, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


@st.cache_resource
def load_engine(module_mtime: float) -> ClinicalRAGEngine:
    return clinical_nlp.ClinicalRAGEngine()


@st.cache_resource
def load_generative_lora():
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    lora_path = resolve_lora_path(LORA_DIR)
    if lora_path is None:
        return None, None, None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    llm_tok = AutoTokenizer.from_pretrained(BASE_LLM_ID)
    if llm_tok.pad_token is None:
        llm_tok.pad_token = llm_tok.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(BASE_LLM_ID, torch_dtype=dtype)
    peft_model = PeftModel.from_pretrained(base_model, str(lora_path))
    merged_model = peft_model.merge_and_unload().to(device)
    merged_model.eval()
    return llm_tok, merged_model, device


def gecmis_yukle() -> list[dict]:
    if not CHAT_HISTORY_PATH.exists():
        return []
    try:
        data = json.loads(CHAT_HISTORY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def gecmis_kaydet(sohbetler: list[dict]) -> None:
    try:
        CHAT_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        CHAT_HISTORY_PATH.write_text(
            json.dumps(sohbetler[:25], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def sohbet_basligi_uret(mesaj: str) -> str:
    temiz = " ".join((mesaj or "").split()).strip()
    return (temiz[:30].rstrip() + "…") if len(temiz) > 31 else (temiz or "Yeni sohbet")


def yeni_sohbet_olustur() -> dict:
    return {
        "id": uuid.uuid4().hex[:10],
        "title": "Yeni sohbet",
        "updated_at": time.time(),
        "messages": [],
        "aktif_ilaclar": [],
    }


def aktif_sohbet_al() -> dict:
    sohbetler = st.session_state.sohbetler
    aktif_id = st.session_state.aktif_sohbet_id
    for s in sohbetler:
        if s["id"] == aktif_id:
            return s
    yeni = yeni_sohbet_olustur()
    sohbetler.insert(0, yeni)
    st.session_state.aktif_sohbet_id = yeni["id"]
    return yeni


def baglam_metni_olustur(
    engine: ClinicalRAGEngine,
    soru: str,
    aktif_ilaclar: list[str],
    eksik_ilaclar: list[str],
    eksik_detay: dict[str, str],
    esdeger_eslesmeler: list[dict],
    kaynaklar: list[dict],
    hasta_profili: list[str] | None = None,
) -> str:
    ilac_ozet = ", ".join(
        f"{gorunum_ad(i)} [{engine.ilac_bilgi.get(i, {}).get('tam_adi', gorunum_ad(i))}] ({engine.ilac_etken_map.get(i, '')})"
        for i in aktif_ilaclar
    ) or "Yok"
    parcalar = [f"Kayıtlı ve konuşulan ilaçlar: {ilac_ozet}"]
    if hasta_profili:
        profil_adlar = [HASTA_PROFIL_ETIKETLERI[p][0] for p in hasta_profili if p in HASTA_PROFIL_ETIKETLERI]
        if profil_adlar:
            parcalar.append(f"HASTA PROFİLİ (ÖNEMLİ): {', '.join(profil_adlar)}")
    if esdeger_eslesmeler:
        es_satir = "; ".join(
            f"{e['sorulan']} -> aynı etken madde ({e['etken']}) içeren {gorunum_ad(e['eslesen'])}"
            for e in esdeger_eslesmeler
        )
        parcalar.append(f"EŞDEĞER EŞLEŞTİRME NOTU: {es_satir}")
    if eksik_ilaclar:
        eksik_liste = [
            f"{ad} ({eksik_detay[ad]})" if ad in eksik_detay else ad
            for ad in eksik_ilaclar
        ]
        parcalar.append(f"VERİTABANINDA OLMAYAN İLAÇLAR: {', '.join(eksik_liste)}")
    parcalar.append("PROSPEKTÜS KAYNAKLARI:")
    for k in kaynaklar:
        etken = engine.ilac_etken_map.get(k["ilac"], "")
        bolum_ad = BOLUM_OKUNUR.get(k["bolum"], k["bolum"])
        parcalar.append(f"[{gorunum_ad(k['ilac'])} ({etken}) - {bolum_ad}]: {k['metin'][:850]}")
    parcalar.append(f"\nKULLANICI SORUSU: {soru}")
    return "\n".join(parcalar)


@st.cache_data(ttl=3600, show_spinner=False)
def gemini_modelleri_al(api_key: str) -> list[str]:
    """API anahtarının erişebildiği güncel Gemini modellerini canlı olarak listeler."""
    if not api_key:
        return []
    for req_kwargs in (
        {"headers": {"x-goog-api-key": api_key}},
        {"params": {"key": api_key}},
    ):
        try:
            r = requests.get("https://generativelanguage.googleapis.com/v1beta/models", timeout=6, **req_kwargs)
            if not r.ok:
                continue
            modeller = []
            for m in r.json().get("models", []):
                methods = m.get("supportedGenerationMethods") or []
                if "generateContent" not in methods:
                    continue
                name = str(m.get("name") or "").replace("models/", "").strip()
                if name.startswith("gemini") and not any(x in name for x in ("embedding", "tts", "image", "audio", "robotics", "computer")):
                    modeller.append(name)

            def _sira(n: str) -> tuple:
                tercih = {
                    "gemini-2.5-flash": 0,
                    "gemini-3-flash-preview": 1,
                    "gemini-2.5-flash-lite": 2,
                    "gemini-flash-latest": 3,
                    "gemini-2.0-flash": 4,
                }
                if n in tercih:
                    return (0, tercih[n], n)
                flash = 0 if "flash" in n else 2
                thinking = 1 if ("thinking" in n or "pro" in n) else 0
                exp = 1 if ("exp" in n or "preview" in n) else 0
                return (1, flash + thinking, exp, n)

            sonuc = sorted(set(modeller), key=_sira)
            if sonuc:
                return sonuc
        except Exception:
            continue
    return []


def gemini_yanit_uret(api_key: str, model_adi: str, gecmis: list[dict], kullanici_baglami: str) -> str:
    """Google AI Studio generateContent API ile takılmadan, hızlı (1-3 sn) ve güvenli yanıt üretir."""
    if not api_key:
        return "Gemini API anahtarı bulunamadı. Sol menüdeki **⚙️ Ayarlar** bölümünden veya Streamlit Cloud Secrets üzerinden `GEMINI_API_KEY` ekleyebilirsin."

    contents = []
    for m in gecmis[-4:]:
        rol = "model" if m["role"] == "assistant" else "user"
        contents.append({"role": rol, "parts": [{"text": m["content"]}]})
    contents.append({"role": "user", "parts": [{"text": kullanici_baglami}]})

    calisan_onbellek = st.session_state.get("calisan_gemini_model")
    canli_modeller = gemini_modelleri_al(api_key)
    aday_modeller = list(
        dict.fromkeys(
            ([calisan_onbellek] if calisan_onbellek else [])
            + canli_modeller[:3]
            + ([model_adi] if model_adi else [])
            + ["gemini-2.5-flash", "gemini-3-flash-preview", "gemini-2.5-flash-lite", "gemini-flash-latest"]
        )
    )[:4]

    son_hata = None
    for m_adi in aday_modeller:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m_adi}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
        gen_cfg: dict = {"temperature": 0.25, "maxOutputTokens": 600}
        if ("2.5" in m_adi or "3" in m_adi) and "flash" in m_adi:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

        payload = {
            "systemInstruction": {"parts": [{"text": SISTEM_PROMPT}]},
            "contents": contents,
            "generationConfig": gen_cfg,
        }

        try:
            r = requests.post(url, headers=headers, json=payload, timeout=12)
            if r.status_code == 400 and "thinkingConfig" in gen_cfg:
                payload["generationConfig"].pop("thinkingConfig", None)
                r = requests.post(url, headers=headers, json=payload, timeout=12)

            if r.status_code == 404:
                detay = ""
                try:
                    detay = r.json().get("error", {}).get("message", "")[:140]
                except Exception:
                    pass
                son_hata = f"404 ({m_adi}): {detay}" if detay else f"404 ({m_adi})"
                continue
            if r.status_code == 429:
                son_hata = f"Kota dolu ({m_adi})"
                continue
            if r.status_code in {400, 401, 403}:
                detay = ""
                try:
                    detay = r.json().get("error", {}).get("message", "")[:180]
                except Exception:
                    pass
                return (
                    "Gemini API isteği reddedildi. Lütfen `GEMINI_API_KEY` değerini kontrol et"
                    f"{(' (' + detay + ')') if detay else ''}."
                )

            r.raise_for_status()
            veri = r.json()
            parcalar = []
            for cand in veri.get("candidates", []):
                for part in cand.get("content", {}).get("parts", []):
                    if part.get("thought"):
                        continue
                    txt = part.get("text", "")
                    if txt:
                        parcalar.append(txt)
            yanit = "".join(parcalar).strip()
            if yanit:
                st.session_state["calisan_gemini_model"] = m_adi
                return yanit
            son_hata = f"Boş yanıt ({m_adi})"
        except requests.exceptions.Timeout:
            son_hata = f"Zaman aşımı ({m_adi})"
            continue
        except Exception as e:
            son_hata = re.sub(r"key=[^&\s]+", "key=***", str(e))[:160]
            continue

    return f"Gemini API yanıt üretemedi ({son_hata or 'bilinmeyen hata'}). Ayarlar'dan Groq (`GROQ_API_KEY`) veya Ham Prospektüs moduna geçebilirsin."


def groq_stream_yanit(api_key: str, model_adi: str, gecmis: list[dict], kullanici_baglami: str):
    """Groq OpenAI-uyumlu REST SSE API ile akıcı yanıt üretir."""
    if not api_key:
        yield "Groq API anahtarı bulunamadı. Sol menüdeki **⚙️ Ayarlar** bölümünden veya Streamlit Cloud Secrets üzerinden `GROQ_API_KEY` ekleyebilirsin."
        return

    mesajlar = [{"role": "system", "content": SISTEM_PROMPT}]
    for m in gecmis[-4:]:
        mesajlar.append({"role": m["role"], "content": m["content"]})
    mesajlar.append({"role": "user", "content": kullanici_baglami})

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model_adi,
        "messages": mesajlar,
        "stream": True,
        "temperature": 0.25,
        "max_tokens": 500,
    }
    try:
        with requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=payload, stream=True, timeout=60) as r:
            if r.status_code in {401, 403}:
                yield "Groq API anahtarı geçersiz görünüyor. `GROQ_API_KEY` değerini kontrol edebilirsin."
                return
            if r.status_code == 429:
                yield "Groq anlık istek sınırına ulaşıldı; birkaç saniye sonra tekrar deneyebilirsin."
                return
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                veri_str = line[5:].strip()
                if not veri_str or veri_str == "[DONE]":
                    break
                try:
                    veri = json.loads(veri_str)
                except Exception:
                    continue
                delta = veri.get("choices", [{}])[0].get("delta", {}).get("content", "")
                if delta:
                    yield delta
    except Exception as e:
        yield f"Groq API yanıt üretirken hata oluştu: {e}"


def ollama_stream_yanit(model_adi: str, gecmis: list[dict], kullanici_baglami: str):
    mesajlar = [{"role": "system", "content": SISTEM_PROMPT}]
    for m in gecmis[-4:]:
        mesajlar.append({"role": m["role"], "content": m["content"]})
    mesajlar.append({"role": "user", "content": kullanici_baglami})

    payload = {
        "model": model_adi,
        "messages": mesajlar,
        "stream": True,
        "options": {"temperature": 0.25, "repeat_penalty": 1.15, "num_ctx": 4096, "num_predict": 450},
    }
    try:
        with requests.post(f"{OLLAMA_URL}/api/chat", json=payload, stream=True, timeout=120) as r:
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                if not line:
                    continue
                veri = json.loads(line)
                parca = veri.get("message", {}).get("content", "")
                if parca:
                    yield parca
                if veri.get("done"):
                    break
    except requests.exceptions.ConnectionError:
        yield "Ollama servisine ulaşılamıyor. Yeni bir terminalde `ollama serve` çalıştırıp tekrar deneyebilirsin."
    except Exception as e:
        yield f"Ollama yanıt üretirken hata oluştu: {e}"


def lora_ile_yanit(soru: str, aktif_ilaclar: list[str], kaynaklar: list[dict]) -> str:
    llm_tok, llm_model, llm_device = load_generative_lora()
    if llm_model is None:
        return "LoRA modeli `models/qwen_ilac_lora` yolunda bulunamadı."
    baglam = "\n".join(f"[{gorunum_ad(k['ilac'])} - {k['bolum']}]: {k['metin'][:800]}" for k in kaynaklar[:2])
    messages = [
        {"role": "system", "content": "Verilen prospektüs bilgisine sadık kalarak soruyu günlük, sade Türkçeyle yanıtla."},
        {"role": "user", "content": f"Soru: {', '.join(gorunum_ad(x) for x in aktif_ilaclar)} - {soru}\n\nProspektüs Kaynağı:\n{baglam}"},
    ]
    prompt = llm_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = llm_tok(prompt, return_tensors="pt", truncation=True, max_length=768).to(llm_device)
    with torch.no_grad():
        out = llm_model.generate(
            **inputs,
            max_new_tokens=180,
            do_sample=False,
            repetition_penalty=1.1,
            pad_token_id=llm_tok.pad_token_id,
        )
    return llm_tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def risk_rozeti_ciz(risk_bilgisi: tuple[str, float] | list | None):
    if not risk_bilgisi:
        return
    etiket, guven = risk_bilgisi[0], float(risk_bilgisi[1])
    baslik, tur = RISK_GORUNUM.get(etiket, (etiket, "caption"))
    metin = f"**{baslik}** · Güven: %{guven * 100:.0f}"
    if tur == "error":
        st.error(metin, icon="🚨")
    elif tur == "warning":
        st.warning(metin, icon="⚠️")
    else:
        st.caption(metin)


def uyari_kutulari_ciz(
    eksik_ilaclar: list[str],
    eksik_detay: dict[str, str],
    esdegerler: list[dict],
    yazim_duzeltmeleri: list[dict] | None = None,
):
    if yazim_duzeltmeleri:
        d_satir = " · ".join(f"*{y['yazilan']}* → **{y['algilanan']}**" for y in yazim_duzeltmeleri)
        st.caption(f"✏️ Yazım düzeltildi: {d_satir}")
    if esdegerler:
        satirlar = []
        for e in esdegerler:
            tip = e.get("tip")
            etiket = "kök etken" if tip == "tuz_esdegeri" else ("güncel eşdeğer" if tip == "eski_marka" else "ortak etken")
            satirlar.append(f"**{e['sorulan']}** → **{gorunum_ad(e['eslesen'])}** *({etiket}: {e['etken']})*")
        st.caption("ℹ️ Eşdeğer prospektüs: " + " | ".join(satirlar))
    if eksik_ilaclar:
        parcalar = [
            f"**{ad}** *({eksik_detay[ad]})*" if ad in eksik_detay else f"**{ad}**"
            for ad in eksik_ilaclar
        ]
        st.info(
            f"Birebir eşdeğer prospektüsü bulunmayan ilaç: {', '.join(parcalar)} — "
            "kesin bilgi için resmi prospektüsü veya eczacınıza danışın."
        )


def kaynak_expander_ciz(kaynaklar: list[dict]):
    if not kaynaklar:
        return
    with st.expander("Resmi TİTCK Prospektüs Kaynakları"):
        for k in kaynaklar:
            bolum_ad = BOLUM_OKUNUR.get(k["bolum"], k["bolum"])
            baslik = f"**{gorunum_ad(k['ilac'])} — {bolum_ad}**"
            if str(k.get("kt_url", "")).startswith("http"):
                baslik += f" · [Resmi KT PDF]({k['kt_url']})"
            st.markdown(f"{baslik}\n> {k['metin']}")


def takip_sorulari_uret(aktif_ilaclar: list[str], son_soru: str) -> list[str]:
    """Konuşulan ilaca ve son sorunun konusuna göre 3 bağlama uygun takip sorusu üretir."""
    if not aktif_ilaclar:
        return []

    alt = norm_key(son_soru)
    if len(aktif_ilaclar) >= 2:
        ad1 = gorunum_ad(aktif_ilaclar[0]).split("(")[0].strip()
        ad2 = gorunum_ad(aktif_ilaclar[1]).split("(")[0].strip()
        adaylar = [
            f"{ad1} ve {ad2} arasında kaç saat bırakılmalı?",
            f"{ad1} mideye dokunur mu, nasıl alınmalı?",
            f"{ad1} olası yan etkileri nelerdir?",
            f"{ad2} kullanırken nelere dikkat etmeliyim?",
        ]
        return [s for s in adaylar if norm_key(s) != alt][:3]

    # Tek ilaç: kullanıcının az önce sorduğu konuyu atlayıp sıradaki en yararlı 3 soruyu öner
    havuz = [
        (("ac mi", "tok mu", "yemek", "yiyecek", "ac karnina", "tok karnina"), "Aç mı tok mu (yemekle) alınır?"),
        (("kac tane", "kac kez", "en fazla", "gunde", "doz", "nasil kullan"), "Günde en fazla kaç tane, nasıl alınır?"),
        (("yan etki", "uyku", "bulanti", "dokuntu"), "Olası yan etkileri nelerdir?"),
        (("hamile", "gebe", "emzir"), "Hamilelikte veya emzirirken kullanılır mı?"),
        (("alkol", "bira", "sarap"), "Alkolle birlikte alınabilir mi?"),
        (("sakla", "dolap", "derece"), "Nasıl saklanmalıdır?"),
        (("etkiles", "birlikte", "diger ilac"), "Diğer ilaçlarla etkileşimi var mı?"),
    ]
    secilen = []
    for anahtarlar, soru in havuz:
        if any(a in alt for a in anahtarlar):
            continue
        secilen.append(soru)
        if len(secilen) == 3:
            break
    return secilen


def _sohbet_sorusu_isle(
    engine: ClinicalRAGEngine,
    sohbet: dict,
    prompt: str,
    mod: str,
    secili_model: str | None,
    hasta_profili: list[str],
):
    onceki_gecmis = list(sohbet["messages"])
    if not onceki_gecmis:
        sohbet["title"] = sohbet_basligi_uret(prompt)
    sohbet["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    aktif_ilaclar, eksik_ilaclar, eksik_detay, esdegerler, yazim_duz, yeni_ikili_sorgu = engine.ilaclari_tespit_et(
        prompt, sohbet.get("aktif_ilaclar", [])
    )
    sohbet["aktif_ilaclar"] = aktif_ilaclar

    kaynaklar = engine.kaynak_getir(prompt, aktif_ilaclar, eksik_ilaclar, hasta_profili=hasta_profili)
    eksik_etkilesim = bool(eksik_ilaclar) and (etkilesim_sorusu_mu(prompt) or " ile " in norm_key(prompt))
    risk_bilgisi = engine.hibrit_risk_degerlendir(
        prompt, aktif_ilaclar, eksik_ilaclar, kaynaklar, hasta_profili=hasta_profili
    )

    def _stream_uret(gecmis_kullan: list[dict], baglam: str) -> str:
        if mod == "Gemini API (Bulut)":
            with st.spinner("Yanıt hazırlanıyor..."):
                txt = gemini_yanit_uret(secret_al("GEMINI_API_KEY"), secili_model or "gemini-2.5-flash", gecmis_kullan, baglam)
            st.markdown(txt)
            return txt
        if mod == "Groq API (Bulut)":
            return st.write_stream(
                groq_stream_yanit(secret_al("GROQ_API_KEY"), secili_model or "llama-3.3-70b-versatile", gecmis_kullan, baglam)
            ) or ""
        return st.write_stream(ollama_stream_yanit(secili_model or "qwen2.5:3b", gecmis_kullan, baglam)) or ""

    stream_aktif = (
        (mod == "Gemini API (Bulut)" and bool(secret_al("GEMINI_API_KEY")))
        or (mod == "Groq API (Bulut)" and bool(secret_al("GROQ_API_KEY")))
        or (mod == "Ollama (Yerel Sohbet)" and bool(secili_model))
    )

    with st.chat_message("assistant"):
        uyari_kutulari_ciz(eksik_ilaclar, eksik_detay, esdegerler, yazim_duz)

        if not aktif_ilaclar:
            if eksik_ilaclar:
                eksik_yazi = ", ".join(
                    f"**{ad}** *({eksik_detay[ad]})*" if ad in eksik_detay else f"**{ad}**"
                    for ad in eksik_ilaclar
                )
                yanit = (
                    f"{eksik_yazi} için birebir eşdeğer bir KT prospektüsü bulunmadığından "
                    "kesin bir bilgi veya etkileşim yorumu yapamıyorum. Emin olmak için doktor veya eczacına danışabilirsin."
                )
            else:
                yanit = (
                    "Hangi ilaç hakkında bilgi almak istediğini yazar mısın? "
                    "İlaç adını, etken maddesini veya iki ilacın birlikte kullanımını sorabilirsin."
                )
            st.markdown(yanit)
        elif stream_aktif:
            if eksik_etkilesim:
                aktif_gor = ", ".join(gorunum_ad(x) for x in aktif_ilaclar)
                guvenli_on_not = (
                    f"**{', '.join(eksik_ilaclar)}** için birebir eşdeğer prospektüs bulunmadığından "
                    f"**{aktif_gor}** ile birlikte kullanımına dair kesin bir yorum yapamıyorum. "
                    "Yalnızca kayıtlı ilacın genel etkileşim uyarıları şunlardır:\n\n"
                )
                ozet_prompt = (
                    f"Yalnızca {aktif_gor} ilacının verilen prospektüs kaynağındaki "
                    "genel ilaç etkileşimi uyarılarını 2-3 kısa ve sade Türkçe cümleyle özetle; "
                    "sonunda kısaca doktor veya eczacıya danışmayı hatırlat."
                )
                baglam = baglam_metni_olustur(engine, ozet_prompt, aktif_ilaclar, [], {}, [], kaynaklar, hasta_profili)
                st.markdown(guvenli_on_not)
                devam = _stream_uret([], baglam)
                yanit = guvenli_on_not + devam
            else:
                gecmis_kullan = [] if yeni_ikili_sorgu else onceki_gecmis
                baglam = baglam_metni_olustur(
                    engine, prompt, aktif_ilaclar, eksik_ilaclar, eksik_detay, esdegerler, kaynaklar, hasta_profili
                )
                yanit = _stream_uret(gecmis_kullan, baglam)
        elif mod == "Qwen2.5 LoRA (Fine-Tuned)":
            with st.spinner("Yanıt hazırlanıyor..."):
                if eksik_etkilesim:
                    aktif_gor = ", ".join(gorunum_ad(x) for x in aktif_ilaclar)
                    guvenli_on_not = (
                        f"**{', '.join(eksik_ilaclar)}** için birebir eşdeğer prospektüs bulunmadığından "
                        f"**{aktif_gor}** ile birlikte kullanımına dair kesin bir yorum yapamıyorum. "
                        "Yalnızca kayıtlı ilacın genel etkileşim uyarıları şunlardır:\n\n"
                    )
                    ozet_prompt = f"Yalnızca {aktif_gor} ilacının genel etkileşim uyarılarını sade dille özetle."
                    yanit = guvenli_on_not + lora_ile_yanit(ozet_prompt, aktif_ilaclar, kaynaklar)
                else:
                    yanit = lora_ile_yanit(prompt, aktif_ilaclar, kaynaklar)
            st.markdown(yanit)
        else:
            if mod != "Ham Prospektüs":
                st.caption("ℹ️ Aktif sohbet API anahtarı/servisi bulunmadığından doğrudan resmi TİTCK prospektüs özeti gösteriliyor.")
            satirlar = [
                f"**{gorunum_ad(k['ilac'])}** (*{BOLUM_OKUNUR.get(k['bolum'], k['bolum'])}*): {k['metin'][:420]}…"
                for k in kaynaklar[:2]
            ]
            yanit = "\n\n".join(satirlar)
            st.markdown(yanit)

        risk_rozeti_ciz(risk_bilgisi)
        kaynak_expander_ciz(kaynaklar)

    sohbet["messages"].append({
        "role": "assistant",
        "content": yanit,
        "risk": list(risk_bilgisi) if risk_bilgisi else None,
        "eksik": eksik_ilaclar,
        "eksik_detay": eksik_detay,
        "esdeger": esdegerler,
        "yazim": yazim_duz,
        "kaynaklar": kaynaklar,
    })
    sohbet["updated_at"] = time.time()
    st.session_state.sohbetler = [sohbet] + [s for s in st.session_state.sohbetler if s["id"] != sohbet["id"]]
    gecmis_kaydet([s for s in st.session_state.sohbetler if s.get("messages")])


def render_ui():
    st.set_page_config(page_title="İlaç Danışmanı", page_icon="💊", layout="centered")

    if "tema" not in st.session_state:
        st.session_state.tema = tercih_yukle().get("tema", "koyu")

    st.markdown(tema_css_olustur(st.session_state.tema), unsafe_allow_html=True)

    engine = load_engine(Path(clinical_nlp.__file__).stat().st_mtime)

    if "sohbetler" not in st.session_state:
        kayitli = gecmis_yukle()
        yeni = yeni_sohbet_olustur()
        st.session_state.sohbetler = [yeni] + [s for s in kayitli if s.get("messages")]
        st.session_state.aktif_sohbet_id = yeni["id"]

    if "aktif_gorunum" not in st.session_state:
        st.session_state.aktif_gorunum = "sohbet"

    if "hasta_profili" not in st.session_state:
        st.session_state.hasta_profili = []

    if "bekleyen_soru" not in st.session_state:
        st.session_state.bekleyen_soru = None

    # ==================== GEMINI TARZI SOL PANEL ====================
    with st.sidebar:
        st.markdown(
            f'<div class="gemini-brand">{SPARKLE_SVG}<span>İlaç Danışmanı</span></div>',
            unsafe_allow_html=True,
        )

        # Ana navigasyon (ekran görüntüsündeki sol menü hiyerarşisi)
        if st.button(
            "✏️  Yeni sohbet",
            type="primary" if st.session_state.aktif_gorunum == "sohbet" else "secondary",
            use_container_width=True,
            key="nav_yeni_sohbet",
        ):
            mevcut = aktif_sohbet_al()
            if mevcut["messages"]:
                yeni = yeni_sohbet_olustur()
                st.session_state.sohbetler.insert(0, yeni)
                st.session_state.aktif_sohbet_id = yeni["id"]
            st.session_state.aktif_gorunum = "sohbet"
            st.rerun()

        if st.button(
            "⚠️  Etkileşim Kontrolü",
            type="primary" if st.session_state.aktif_gorunum == "matris" else "secondary",
            use_container_width=True,
            key="nav_matris",
        ):
            st.session_state.aktif_gorunum = "matris"
            st.rerun()

        if st.button(
            "🔍  İlaç Rehberi",
            type="primary" if st.session_state.aktif_gorunum == "rehber" else "secondary",
            use_container_width=True,
            key="nav_rehber",
        ):
            st.session_state.aktif_gorunum = "rehber"
            st.rerun()

        if st.button(
            "⚖️  İlaç Karşılaştır",
            type="primary" if st.session_state.aktif_gorunum == "karsilastir" else "secondary",
            use_container_width=True,
            key="nav_karsilastir",
        ):
            st.session_state.aktif_gorunum = "karsilastir"
            st.rerun()

        aktif_profil_sayisi = len(st.session_state.hasta_profili)
        profil_baslik = f"🩺  Hasta Profili ({aktif_profil_sayisi})" if aktif_profil_sayisi else "🩺  Hasta Profili"
        with st.expander(profil_baslik, expanded=False):
            st.caption("Seçtiklerin yanıtlarda dikkate alınır.")
            yeni_profil = []
            for anahtar, (etiket, _) in HASTA_PROFIL_ETIKETLERI.items():
                if st.toggle(etiket, value=(anahtar in st.session_state.hasta_profili), key=f"prof_{anahtar}"):
                    yeni_profil.append(anahtar)
            st.session_state.hasta_profili = yeni_profil

        st.divider()

        # Sohbet geçmişi ("Tümü")
        gecmis_sohbetler = [s for s in st.session_state.sohbetler if s.get("messages")]
        st.markdown('<div class="sidebar-section-label">Tümü</div>', unsafe_allow_html=True)
        if not gecmis_sohbetler:
            st.caption("Henüz sohbet geçmişi yok.")
        else:
            for s in gecmis_sohbetler[:16]:
                secili_mi = (
                    st.session_state.aktif_gorunum == "sohbet"
                    and s["id"] == st.session_state.aktif_sohbet_id
                )
                c1, c2 = st.columns([0.82, 0.18], gap="small", vertical_alignment="center")
                if c1.button(
                    s["title"],
                    type="primary" if secili_mi else "secondary",
                    key=f"chat_{s['id']}",
                    use_container_width=True,
                ):
                    st.session_state.aktif_sohbet_id = s["id"]
                    st.session_state.aktif_gorunum = "sohbet"
                    st.rerun()
                if c2.button("✕", key=f"del_{s['id']}", help="Sohbeti sil"):
                    st.session_state.sohbetler = [x for x in st.session_state.sohbetler if x["id"] != s["id"]]
                    if st.session_state.aktif_sohbet_id == s["id"]:
                        yeni = yeni_sohbet_olustur()
                        st.session_state.sohbetler.insert(0, yeni)
                        st.session_state.aktif_sohbet_id = yeni["id"]
                    gecmis_kaydet([x for x in st.session_state.sohbetler if x.get("messages")])
                    st.rerun()

        st.divider()

        # Alt kısım: Tema değiştirme + Ayarlar
        tema_buton_metni = "☀️  Parlak Moda Geç" if st.session_state.tema == "koyu" else "🌙  Koyu Moda Geç"
        if st.button(tema_buton_metni, use_container_width=True, key="btn_tema_degistir"):
            st.session_state.tema = "acik" if st.session_state.tema == "koyu" else "koyu"
            tercih_kaydet({"tema": st.session_state.tema})
            st.rerun()

        ollama_modelleri = ollama_modelleri_al()
        lora_var = resolve_lora_path(LORA_DIR) is not None
        gemini_var = bool(secret_al("GEMINI_API_KEY"))
        groq_var = bool(secret_al("GROQ_API_KEY"))

        secenekler = ["Gemini API (Bulut)", "Groq API (Bulut)"]
        if ollama_modelleri:
            secenekler.append("Ollama (Yerel Sohbet)")
        if lora_var:
            secenekler.append("Qwen2.5 LoRA (Fine-Tuned)")
        secenekler.append("Ham Prospektüs")

        # Akıllı varsayılan motor seçimi (bulutta Gemini/Groq, yerelde Ollama)
        if gemini_var:
            varsayilan_mod_idx = secenekler.index("Gemini API (Bulut)")
        elif groq_var:
            varsayilan_mod_idx = secenekler.index("Groq API (Bulut)")
        elif ollama_modelleri:
            varsayilan_mod_idx = secenekler.index("Ollama (Yerel Sohbet)")
        else:
            varsayilan_mod_idx = secenekler.index("Ham Prospektüs")

        with st.expander("⚙️  Ayarlar", expanded=False):
            mod = st.selectbox("Yanıt Motoru", secenekler, index=varsayilan_mod_idx, key="ayar_mod")
            secili_model = None
            if mod == "Gemini API (Bulut)":
                gem_key = secret_al("GEMINI_API_KEY")
                canli_gem = gemini_modelleri_al(gem_key) if gem_key else []
                gem_opts = canli_gem or ["gemini-2.5-flash", "gemini-flash-latest", "gemini-2.0-flash"]
                secili_model = st.selectbox("Gemini Modeli", gem_opts, index=0, key="ayar_gemini_model")
                if not gemini_var:
                    st.text_input("GEMINI_API_KEY", type="password", placeholder="AQ.... veya AIza...", key="manual_GEMINI_API_KEY")
            elif mod == "Groq API (Bulut)":
                secili_model = st.selectbox("Groq Modeli", ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"], index=0, key="ayar_groq_model")
                if not groq_var:
                    st.text_input("GROQ_API_KEY", type="password", placeholder="gsk_...", key="manual_GROQ_API_KEY")
            elif mod == "Ollama (Yerel Sohbet)":
                varsayilan_idx = ollama_varsayilan_index(ollama_modelleri)
                secili_model = st.selectbox("Model", ollama_modelleri, index=varsayilan_idx, key="ayar_ollama_model")
            if gecmis_sohbetler and st.button("Geçmişi Temizle", use_container_width=True, key="btn_temizle_gecmis"):
                yeni = yeni_sohbet_olustur()
                st.session_state.sohbetler = [yeni]
                st.session_state.aktif_sohbet_id = yeni["id"]
                gecmis_kaydet([])
                st.rerun()

    # ==================== GÖRÜNÜM 1: GEMINI SOHBET ====================
    if st.session_state.aktif_gorunum == "sohbet":
        sohbet = aktif_sohbet_al()

        if st.session_state.hasta_profili:
            etiketler = " · ".join(HASTA_PROFIL_ETIKETLERI[p][0] for p in st.session_state.hasta_profili)
            st.caption(f"🩺 Aktif profil: **{etiketler}**")

        # Bekleyen bir soru varsa hemen sohbet akışına geç
        bekleyen = st.session_state.bekleyen_soru
        if bekleyen:
            st.session_state.bekleyen_soru = None
            for msg in sohbet["messages"]:
                with st.chat_message(msg["role"]):
                    if msg["role"] == "assistant":
                        uyari_kutulari_ciz(msg.get("eksik", []), msg.get("eksik_detay", {}), msg.get("esdeger", []), msg.get("yazim", []))
                    st.markdown(msg["content"])
                    if msg["role"] == "assistant":
                        risk_rozeti_ciz(msg.get("risk"))
                        kaynak_expander_ciz(msg.get("kaynaklar", []))
            _sohbet_sorusu_isle(engine, sohbet, bekleyen, mod, secili_model, st.session_state.hasta_profili)
            st.rerun()

        # Boş sohbette ekran görüntüsündeki ortalanmış "Nereden başlayalım?" tasarımı
        if not sohbet["messages"]:
            st.markdown(
                '<div class="gemini-welcome-wrap">'
                '<div class="gemini-welcome-title">Nereden başlayalım?</div>'
                '<div class="gemini-welcome-sub">İlaç kullanımı, olası yan etkiler veya birlikte kullanım hakkında sorabilirsin</div>'
                "</div>",
                unsafe_allow_html=True,
            )

            with st.form("gemini_hero_form", clear_on_submit=True):
                c_inp, c_btn = st.columns([0.88, 0.12], gap="small", vertical_alignment="center")
                hero_soru = c_inp.text_input(
                    "Soru",
                    placeholder="İlaç, yan etki veya etkileşim sorunuzu yazın...",
                    label_visibility="collapsed",
                )
                gonder = c_btn.form_submit_button("↑", use_container_width=True)
                if gonder and hero_soru.strip():
                    st.session_state.bekleyen_soru = hero_soru.strip()
                    st.rerun()

            st.markdown('<div class="welcome-chips-row">', unsafe_allow_html=True)
            chip_cols = st.columns(len(ORNEK_SORULAR), gap="small")
            for idx, (col, (kisa_etiket, tam_soru)) in enumerate(zip(chip_cols, ORNEK_SORULAR)):
                if col.button(kisa_etiket, key=f"chip_{idx}", use_container_width=True):
                    st.session_state.bekleyen_soru = tam_soru
                    st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)
            st.markdown(
                '<div class="gemini-disclaimer">'
                "İlaç Danışmanı resmi TİTCK prospektüslerine dayanır; tıbbi teşhis yerine geçmez, doktor veya eczacınıza danışın."
                "</div>",
                unsafe_allow_html=True,
            )

        else:
            # Aktif sohbet görünümü
            for msg in sohbet["messages"]:
                with st.chat_message(msg["role"]):
                    if msg["role"] == "assistant":
                        uyari_kutulari_ciz(
                            msg.get("eksik", []),
                            msg.get("eksik_detay", {}),
                            msg.get("esdeger", []),
                            msg.get("yazim", []),
                        )
                    st.markdown(msg["content"])
                    if msg["role"] == "assistant":
                        risk_rozeti_ciz(msg.get("risk"))
                        kaynak_expander_ciz(msg.get("kaynaklar", []))

            # Son asistan yanıtının hemen altında bağlama uygun 3 hızlı takip çipi
            if sohbet["messages"] and sohbet["messages"][-1]["role"] == "assistant" and sohbet.get("aktif_ilaclar"):
                son_kullanici_sorusu = next(
                    (m["content"] for m in reversed(sohbet["messages"]) if m["role"] == "user"),
                    "",
                )
                takip_listesi = takip_sorulari_uret(sohbet["aktif_ilaclar"], son_kullanici_sorusu)
                if takip_listesi:
                    st.markdown('<div class="followup-label">Devam etmek için sorabilirsin</div>', unsafe_allow_html=True)
                    fcols = st.columns(len(takip_listesi), gap="small")
                    for fidx, (fcol, fsoru) in enumerate(zip(fcols, takip_listesi)):
                        if fcol.button(fsoru, key=f"followup_{sohbet['id']}_{len(sohbet['messages'])}_{fidx}", use_container_width=True):
                            st.session_state.bekleyen_soru = fsoru
                            st.rerun()

            st.markdown(
                '<div class="gemini-disclaimer">'
                "İlaç Danışmanı resmi TİTCK prospektüslerine dayanır; tıbbi teşhis yerine geçmez, doktor veya eczacınıza danışın."
                "</div>",
                unsafe_allow_html=True,
            )

            if gelen_soru := st.chat_input("İlaç veya etkileşim sorunuzu yazın..."):
                _sohbet_sorusu_isle(
                    engine=engine,
                    sohbet=sohbet,
                    prompt=gelen_soru,
                    mod=mod,
                    secili_model=secili_model,
                    hasta_profili=st.session_state.hasta_profili,
                )
                st.rerun()

    # ==================== GÖRÜNÜM 2: ÇOKLU ETKİLEŞİM KONTROLÜ ====================
    elif st.session_state.aktif_gorunum == "matris":
        st.subheader("Çoklu İlaç Etkileşim Kontrolü")
        st.caption("Kullandığın 2 ile 6 ilacı seç; farmakolojik sınıf ve resmi TİTCK prospektüs etkileşimleri tüm çiftler için analiz edilsin.")

        secili = st.multiselect(
            "İlaç listeni oluştur",
            options=engine.ilac_listesi,
            format_func=lambda x: f"{gorunum_ad(x)} — {engine.ilac_etken_map.get(x, '')}",
            max_selections=6,
            placeholder="İlaç adı yazarak seç (örn. Apranax, Coraspin, Beloc, Cipralex)...",
        )

        if len(secili) < 2:
            st.info("Karşılaştırma yapabilmek için en az **2 ilaç** seçmelisin.")
        else:
            with st.spinner("İlaç çiftleri analiz ediliyor..."):
                sonuclar = engine.coklu_etkilesim_analiz(secili)

            yuksek_s = sum(1 for r in sonuclar if r["seviye"] == "yuksek")
            dikkat_s = sum(1 for r in sonuclar if r["seviye"] == "dikkat")
            bilgi_s = sum(1 for r in sonuclar if r["seviye"] == "bilgi")

            c1, c2, c3 = st.columns(3)
            c1.metric("🔴 Yüksek Riskli Çift", yuksek_s)
            c2.metric("🟡 Dikkat Gerektiren", dikkat_s)
            c3.metric("🟢 Belirgin Uyarı Yok", bilgi_s)

            st.divider()
            for r in sonuclar:
                sev = r["seviye"]
                rozet = {"yuksek": "🔴 Yüksek Risk", "dikkat": "🟡 Dikkat Gerektirir", "bilgi": "🟢 Belirgin Uyarı Yok"}[sev]
                sinif_ozet_a = ", ".join(r["siniflar_a"]) or engine.ilac_etken_map.get(r["ilac_a"], "")
                sinif_ozet_b = ", ".join(r["siniflar_b"]) or engine.ilac_etken_map.get(r["ilac_b"], "")

                notlar_html = "".join(f"<p style='margin:0.35rem 0 0 0;font-size:0.9rem;'>• {n}</p>" for n in r["notlar"])
                if not notlar_html:
                    notlar_html = (
                        "<p style='margin:0.35rem 0 0 0;font-size:0.88rem;opacity:0.75;'>"
                        "Sınıf düzeyinde bilinen majör bir çatışma tespit edilmedi; aşağıdan prospektüs etkileşim metnini inceleyebilirsin."
                        "</p>"
                    )

                st.markdown(
                    f'<div class="matrix-card matrix-{sev}">'
                    f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
                    f"<strong>{r['gorunum_a']}  +  {r['gorunum_b']}</strong>"
                    f"<span style='font-size:0.85rem;font-weight:600;'>{rozet}</span>"
                    f"</div>"
                    f"<div style='font-size:0.8rem;opacity:0.72;margin-top:0.2rem;'>"
                    f"{sinif_ozet_a}  ↔  {sinif_ozet_b}"
                    f"</div>"
                    f"{notlar_html}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if r["kanit_kaynaklar"]:
                    with st.expander(f"Resmi KT Etkileşim Kaynakları ({r['gorunum_a']} & {r['gorunum_b']})"):
                        for k in r["kanit_kaynaklar"]:
                            baslik = f"**{gorunum_ad(k['ilac'])} — {BOLUM_OKUNUR.get(k['bolum'], k['bolum'])}**"
                            if str(k.get("kt_url", "")).startswith("http"):
                                baslik += f" · [Resmi KT PDF]({k['kt_url']})"
                            st.markdown(f"{baslik}\n> {k['metin'][:650]}")

    # ==================== GÖRÜNÜM 3: İLAÇ REHBERİ & MUADİL LİSTESİ ====================
    elif st.session_state.aktif_gorunum == "rehber":
        st.subheader("İlaç Rehberi ve Muadil Listesi")
        st.caption("Bir ilaç seçerek farmakolojik sınıfını, resmi TİTCK prospektüsünü ve aynı etken maddeye sahip tüm muadil markaları inceleyebilirsin.")

        secili_rehber = st.selectbox(
            "İlaç seç veya yazarak ara",
            options=[None] + engine.ilac_listesi,
            format_func=lambda x: "İlaç veya etken madde yaz..." if x is None else f"{gorunum_ad(x)} — {engine.ilac_etken_map.get(x, '')}",
            key="rehber_ilac_sec",
        )

        if secili_rehber:
            info = engine.ilac_bilgi[secili_rehber]
            sinif_etiket = ", ".join(
                FARMAKOLOJIK_SINIFLAR[s]["ad"] for s in info.get("siniflar", []) if s in FARMAKOLOJIK_SINIFLAR
            ) or "Genel"
            pdf_link = f" · <a href='{info['kt_url']}' target='_blank'>Resmi TİTCK KT PDF ↗</a>" if str(info.get("kt_url", "")).startswith("http") else ""

            st.markdown(
                f'<div class="cmp-card">'
                f"<div style='font-size:1.12rem;font-weight:600;'>{info['gorunum_adi']}</div>"
                f"<div style='font-size:0.86rem;opacity:0.82;margin-top:0.2rem;'>"
                f"<strong>Etken madde:</strong> {info['etken_madde']} &nbsp;·&nbsp; <strong>Sınıf:</strong> {sinif_etiket}{pdf_link}"
                f"</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            muadiller = engine.muadilleri_bul(secili_rehber)
            birebir = muadiller["birebir"]
            tuz = muadiller["tuz_esdegerleri"]

            st.markdown(f"**Aynı Etken Maddeye Sahip TİTCK Muadilleri ({len(birebir)})**")
            if birebir:
                haplar = "".join(
                    f"<a class='muadil-pill' href='{m['kt_url']}' target='_blank' title='{m['tam_adi']}'>{m['marka']}</a>"
                    if str(m.get("kt_url", "")).startswith("http")
                    else f"<span class='muadil-pill' title='{m['tam_adi']}'>{m['marka']}</span>"
                    for m in birebir[:60]
                )
                st.markdown(f'<div class="muadil-wrap">{haplar}</div>', unsafe_allow_html=True)
                if len(birebir) > 60:
                    st.caption(f"… ve {len(birebir) - 60} muadil marka daha.")
            else:
                st.caption("TİTCK kataloğunda bu etken madde için ek muadil marka bulunamadı.")

            if tuz:
                with st.expander(f"Aynı Kök Etken / Farklı Tuz Formları ({len(tuz)})"):
                    tuz_haplar = "".join(
                        f"<a class='muadil-pill' href='{m['kt_url']}' target='_blank' title='{m['etken_madde']}'>{m['marka']}</a>"
                        if str(m.get("kt_url", "")).startswith("http")
                        else f"<span class='muadil-pill' title='{m['etken_madde']}'>{m['marka']}</span>"
                        for m in tuz[:40]
                    )
                    st.markdown(f'<div class="muadil-wrap">{tuz_haplar}</div>', unsafe_allow_html=True)

            if st.button("⚖️ Bu ilacı başka bir ilaçla karşılaştır", key="rehber_to_cmp"):
                st.session_state.cmp_ilac_a = secili_rehber
                st.session_state.sel_cmp_a = secili_rehber
                st.session_state.aktif_gorunum = "karsilastir"
                st.rerun()

        st.divider()
        arama = st.text_input("Hızlı katalog araması (tüm TİTCK markaları)", placeholder="Örn: Minoset, Omizol, ibuprofen, metoprolol...")
        if arama.strip():
            q = norm_key(arama)
            eslesen_kat = [k for k in engine.katalog_listesi if q in k["norm_arama"]][:18]
            if eslesen_kat:
                for k in eslesen_kat:
                    eslesen_db_ad, tip = engine._katalogdan_db_coz(k)
                    if eslesen_db_ad:
                        not_ek = " *(kök etken)*" if tip == "tuz_esdegeri" else ""
                        st.caption(f"• **{k['ilac_adi']}** → {gorunum_ad(eslesen_db_ad)}{not_ek} ({k['etken_madde']})")
                    else:
                        st.caption(f"• **{k['ilac_adi']}** *(birebir KT yok)* — {k['etken_madde']}")
            else:
                st.caption("Eşleşen katalog kaydı bulunamadı.")

    # ==================== GÖRÜNÜM 4: YAN YANA İLAÇ KARŞILAŞTIRMA ====================
    elif st.session_state.aktif_gorunum == "karsilastir":
        st.subheader("Yan Yana İlaç Karşılaştırma")
        st.caption("İki ilacın etken maddesini, kullanım amacını, dozajını, gebelik/emzirme uyarılarını ve birlikte kullanım riskini yan yana kıyasla.")

        def _varsayilan_ilac_bul(kisa: str) -> str | None:
            k = norm_key(kisa)
            if k in engine.db_token_map:
                return engine.db_token_map[k]
            return next((ad for ad in engine.ilac_listesi if k in norm_key(ad)), None)

        # Tek tıkla hızlı kıyaslama çipleri
        hizli_ciftler = [
            ("Apranax vs Arveles", "apranax", "arveles"),
            ("Nexium vs Lansor", "nexium", "lansor"),
            ("Parol vs Nurofen", "parol", "nurofen"),
        ]
        hc_cols = st.columns(len(hizli_ciftler), gap="small")
        for idx, (col, (etiket, ka, kb)) in enumerate(zip(hc_cols, hizli_ciftler)):
            if col.button(etiket, key=f"cmp_preset_{idx}", use_container_width=True):
                ia, ib = _varsayilan_ilac_bul(ka), _varsayilan_ilac_bul(kb)
                if ia and ib:
                    st.session_state.cmp_ilac_a = ia
                    st.session_state.cmp_ilac_b = ib
                    st.session_state.sel_cmp_a = ia
                    st.session_state.sel_cmp_b = ib
                    st.rerun()

        col_sel_a, col_sel_b = st.columns(2, gap="medium")
        opts = [None] + engine.ilac_listesi
        idx_a = opts.index(st.session_state.get("cmp_ilac_a")) if st.session_state.get("cmp_ilac_a") in opts else 0
        idx_b = opts.index(st.session_state.get("cmp_ilac_b")) if st.session_state.get("cmp_ilac_b") in opts else 0

        sec_a = col_sel_a.selectbox(
            "1. İlaç",
            options=opts,
            index=idx_a,
            format_func=lambda x: "Birinci ilacı seç..." if x is None else f"{gorunum_ad(x)} ({engine.ilac_etken_map.get(x, '')})",
            key="sel_cmp_a",
        )
        sec_b = col_sel_b.selectbox(
            "2. İlaç",
            options=opts,
            index=idx_b,
            format_func=lambda x: "İkinci ilacı seç..." if x is None else f"{gorunum_ad(x)} ({engine.ilac_etken_map.get(x, '')})",
            key="sel_cmp_b",
        )
        st.session_state.cmp_ilac_a = sec_a
        st.session_state.cmp_ilac_b = sec_b

        if not sec_a or not sec_b:
            st.info("Karşılaştırma için yukarıdan iki ilaç seçebilir veya hazır örneklerden birine tıklayabilirsin.")
        elif sec_a == sec_b:
            st.warning("Farklı iki ilaç seçmelisin.")
        else:
            with st.spinner("Resmi TİTCK prospektüsleri karşılaştırılıyor..."):
                k = engine.ilaclari_karsilastir(sec_a, sec_b)

            a, b = k["a"], k["b"]
            etk = k["etkilesim"]

            # Üst klinik durum özeti (aynı etken / aynı sınıf / birlikte kullanım)
            if k["ayni_etken"]:
                st.error(
                    f"**Aynı Etken Madde (Muadil):** **{a['gorunum_adi']}** ve **{b['gorunum_adi']}** "
                    f"aynı kök etken maddeyi (*{a['etken_madde']}*) içerir; çift doz riski nedeniyle birlikte alınmamalıdır.",
                    icon="🚨",
                )
            elif etk and etk["seviye"] in {"yuksek", "dikkat"}:
                sev_yazi = "Yüksek Risk" if etk["seviye"] == "yuksek" else "Dikkat Gerektirir"
                not_ozet = " ".join(etk["notlar"]) if etk["notlar"] else "Birlikte kullanımda etkileşim uyarısı tespit edildi."
                if etk["seviye"] == "yuksek":
                    st.error(f"**Birlikte Kullanım ({sev_yazi}):** {not_ozet}", icon="🚨")
                else:
                    st.warning(f"**Birlikte Kullanım ({sev_yazi}):** {not_ozet}", icon="⚠️")
            elif k["ortak_siniflar"]:
                st.warning(
                    f"**Aynı Farmakolojik Grup:** Her iki ilaç da **{', '.join(k['ortak_siniflar'])}** grubundadır; "
                    "doktor önerisi olmadan aynı anda kullanılmamalıdır.",
                    icon="⚠️",
                )
            else:
                st.success("İki ilaç farklı etken/sınıf gruplarındadır; sınıf düzeyinde majör bir çatışma tespit edilmedi.", icon="✅")

            # Yan yana karşılaştırma satırları
            def _satir_ciz(baslik: str, metin_a: str, metin_b: str):
                ca, cb = st.columns(2, gap="medium")
                ca.markdown(
                    f'<div class="cmp-card"><div class="cmp-title">{a["gorunum_adi"]} · {baslik}</div>'
                    f'<div class="cmp-body">{metin_a}</div></div>',
                    unsafe_allow_html=True,
                )
                cb.markdown(
                    f'<div class="cmp-card"><div class="cmp-title">{b["gorunum_adi"]} · {baslik}</div>'
                    f'<div class="cmp-body">{metin_b}</div></div>',
                    unsafe_allow_html=True,
                )

            ozet_a = (
                f"<strong>Etken:</strong> {a['etken_madde']}<br>"
                f"<strong>Sınıf:</strong> {', '.join(a['siniflar']) or 'Genel'}<br>"
                + (f"<a href='{a['kt_url']}' target='_blank'>Resmi TİTCK KT PDF ↗</a>" if str(a.get("kt_url", "")).startswith("http") else "")
            )
            ozet_b = (
                f"<strong>Etken:</strong> {b['etken_madde']}<br>"
                f"<strong>Sınıf:</strong> {', '.join(b['siniflar']) or 'Genel'}<br>"
                + (f"<a href='{b['kt_url']}' target='_blank'>Resmi TİTCK KT PDF ↗</a>" if str(b.get("kt_url", "")).startswith("http") else "")
            )
            _satir_ciz("Etken Madde & Sınıf", ozet_a, ozet_b)
            _satir_ciz("Ne İçin Kullanılır?", a["nedir"], b["nedir"])
            _satir_ciz("Nasıl Kullanılır / Dozaj", a["nasil_kullanilir"], b["nasil_kullanilir"])
            _satir_ciz("Gebelik & Emzirme", a["gebelik_emzirme"], b["gebelik_emzirme"])
            _satir_ciz("Olası Yan Etkiler", a["yan_etkiler"], b["yan_etkiler"])
            _satir_ciz("Saklama Koşulları", a["saklanmasi"], b["saklanmasi"])


if __name__ == "__main__" or st.runtime.exists():
    render_ui()
