from html import escape
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import streamlit as st

from src.intent import ArabicFAQIntentClassifier
from src.retrieval import ArabicFAQRetriever
from src.reranking import IntentAwareReranker

# =====================================================================
# Configuration
# =====================================================================

BASE_DIR = Path(__file__).resolve().parent
HF_REPO_ID = "AbdelrahmanAkl/Arabic-FAQ-RAG"
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
RETRIEVAL_TOP_K = 10
FINAL_TOP_K = 5
FILTER_POOL_K = 250
RERANK_ALPHA = 0.03
MAX_HISTORY = 4
ALL_OPTION = "__ALL__"

BRAND = "مُجيب"  # change to your client's brand name
TAGLINE = "مساعد الأسئلة الشائعة"
GITHUB_URL = "https://github.com/AbdelrhmanAkl/Arabic-FAQ-RAG"

EXAMPLES = [
    "أريد إغلاق حسابي",
    "كيف أرقّي باقتي؟",
    "انقطعت الكهرباء عن منزلي",
    "كيف أسترجع مبلغاً بعد فشل الدفع؟",
]

# Offline benchmark figures from notebooks/Arabic_FAQ_RAG.ipynb (steps 7F & 7I), 500 test queries.
# Reference evaluation numbers — update them if you re-evaluate.
CLASSIFIER_METRICS = (
    ("دقة فهم نوع السؤال", "89.6%"),
    ("Macro F1", "89.5%"),
    ("عدد أسئلة الاختبار", "500"),
)
INTENT_ALIGNMENT = (
    ("البحث الدلالي فقط (E5)", 46.6, False),
    ("E5 + BGE reranker", 47.6, False),
    ("E5 + تصنيف النية (المستخدم هنا)", 79.8, True),
    ("E5 + النية الصحيحة (حد أعلى)", 85.2, False),
)

# =====================================================================
# Arabic Labels & Helpers
# =====================================================================

INTENTS = {
    "account or subscription management (upgrade, renewal, closing)": "إدارة الحساب أو الاشتراك",
    "availability, coverage or delivery time": "التوفر والتغطية ومواعيد التوصيل",
    "billing dispute or a charge on the account": "اعتراض على فاتورة أو خصم",
    "comparison between two products or plans": "مقارنة بين منتجين أو باقتين",
    "policy (refund, cancellation, warranty, exchange)": "الاسترجاع والإلغاء والضمان",
    "pricing or fees": "الأسعار والرسوم",
    "product or plan details (specs, what is included)": "تفاصيل المنتج أو الباقة",
    "troubleshooting a problem with the product or service": "حل مشكلة في الخدمة",
}

DOMAINS = {
    "airline": "طيران",
    "car insurance": "تأمين سيارات",
    "courier / parcel delivery": "شحن وتوصيل الطرود",
    "e-commerce marketplace": "تجارة إلكترونية",
    "electricity utility": "كهرباء",
    "food delivery app": "توصيل طعام",
    "furniture store": "أثاث",
    "gym / fitness club chain": "نوادٍ رياضية",
    "health insurance": "تأمين صحي",
    "hotel chain": "فنادق",
    "internet service provider": "إنترنت",
    "mobile wallet / payments app": "محفظة ومدفوعات",
    "online electronics store": "إلكترونيات",
    "private hospital group": "مستشفيات خاصة",
    "retail bank": "بنك تجزئة",
    "ride-hailing app": "نقل ركاب",
    "streaming service": "بث رقمي",
    "telecom / mobile network": "اتصالات",
    "water utility": "مياه",
}

COUNTRIES = {
    "Algeria": "الجزائر",
    "Bahrain": "البحرين",
    "Egypt": "مصر",
    "Iraq": "العراق",
    "Jordan": "الأردن",
    "Kuwait": "الكويت",
    "Lebanon": "لبنان",
    "Morocco": "المغرب",
    "Oman": "عُمان",
    "Qatar": "قطر",
    "Saudi Arabia": "السعودية",
    "Tunisia": "تونس",
    "the United Arab Emirates": "الإمارات",
}

_ALL = {**INTENTS, **DOMAINS, **COUNTRIES}


def ar_raw(value) -> str:
    text = str(value)
    return _ALL.get(text, text)


def ar(value) -> str:
    return escape(ar_raw(value))


def clean_line(text: str, max_len: int = 70) -> str:
    compact = " ".join(str(text).split())
    return compact if len(compact) <= max_len else compact[:max_len].rstrip() + "…"


# =====================================================================
# Clean Minimalist Styles (Light, Calm, RTL-First)
# =====================================================================

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap');

:root {
    --bg: #f7f9fb;
    --surface: #ffffff;
    --soft: #f1f5f9;
    --ink: #0f172a;
    --ink-2: #334155;
    --muted: #64748b;
    --line: #e2e8f0;
    --line-strong: #cbd5e1;
    --accent: #0e7490;
    --accent-hover: #155e75;
    --accent-soft: #ecfeff;
    --accent-border: #a5f3fc;
    --ok: #059669;
    --ok-soft: #ecfdf5;
    --warn-bg: #fffbeb;
    --warn-border: #fde68a;
    --warn-ink: #92400e;
    --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04);
    --shadow-md: 0 10px 30px -18px rgba(15, 23, 42, 0.16), 0 1px 3px rgba(15, 23, 42, 0.04);
    --radius: 16px;
}

html, body, .stApp, p, div, textarea, button, input, label, select, table, span, li {
    font-family: 'IBM Plex Sans Arabic', Tahoma, sans-serif;
}

.stApp {
    direction: rtl;
    background:
        radial-gradient(680px 260px at 50% -60px, rgba(14, 116, 144, 0.065), transparent 70%),
        var(--bg);
    color: var(--ink);
}

.block-container {
    max-width: 780px !important;
    padding: 1.8rem 1.15rem 3rem !important;
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent !important; height: 2rem; }
code, pre { direction: ltr; text-align: left; }
[data-testid="stMarkdownContainer"] p,
[data-testid="stWidgetLabel"] p { color: inherit; }

/* ---------------- Minimal Top Bar ---------------- */
.mj-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.8rem;
    padding-bottom: 1rem;
    margin-bottom: 0.9rem;
    border-bottom: 1px solid var(--line);
}

.mj-brand {
    display: flex;
    align-items: center;
    gap: 0.65rem;
}

.mj-logo {
    width: 38px;
    height: 38px;
    border-radius: 11px;
    background: linear-gradient(145deg, #0f172a 0%, #0e7490 100%);
    color: #ffffff;
    font-weight: 700;
    font-size: 1.18rem;
    display: grid;
    place-items: center;
    box-shadow: 0 6px 14px -8px rgba(14, 116, 144, 0.7);
}

.mj-brand b {
    display: block;
    font-size: 1.05rem;
    line-height: 1.25;
    color: var(--ink);
}

.mj-brand small {
    display: block;
    font-size: 0.75rem;
    color: var(--muted);
    line-height: 1.3;
}

.mj-top-meta {
    display: flex;
    align-items: center;
    gap: 0.6rem;
}

.mj-status {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.76rem;
    font-weight: 500;
    color: var(--ink-2);
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 0.24rem 0.72rem;
}

.mj-status i {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #10b981;
}
.mj-status.busy i { background: #f59e0b; }
.mj-status.down i { background: #ef4444; }

.mj-link {
    font-size: 0.76rem;
    font-weight: 500;
    color: var(--muted) !important;
    text-decoration: none !important;
    padding: 0.22rem 0.55rem;
    border-radius: 8px;
    transition: color 0.15s, background 0.15s;
}
.mj-link:hover {
    color: var(--accent) !important;
    background: var(--accent-soft);
}

/* ---------------- Quiet Tabs ---------------- */
[data-testid="stTabs"] [role="tablist"] {
    gap: 0.3rem !important;
    border-bottom: 1px solid var(--line) !important;
    margin-bottom: 1.1rem !important;
    background: transparent !important;
}

[data-testid="stTabs"] [role="tab"] {
    color: var(--muted) !important;
    font-size: 0.9rem !important;
    font-weight: 500 !important;
    padding: 0.45rem 0.95rem 0.6rem !important;
    border-radius: 10px 10px 0 0 !important;
}

[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: var(--accent) !important;
    font-weight: 700 !important;
}

.react-aria-SelectionIndicator,
[data-baseweb="tab-highlight"] {
    background: var(--accent) !important;
    height: 2.5px !important;
    border-radius: 99px !important;
}

/* ---------------- Friendly Greeting ---------------- */
.mj-greet {
    text-align: center;
    padding: 0.95rem 0 1.15rem;
}

.mj-greet h1 {
    font-size: clamp(1.48rem, 4.2vw, 1.95rem);
    font-weight: 700;
    color: var(--ink);
    margin: 0;
    padding: 0;
    line-height: 1.4;
    letter-spacing: 0;
}

.mj-greet p {
    font-size: 0.94rem;
    color: var(--muted);
    margin: 0.35rem auto 0;
    max-width: 520px;
    line-height: 1.7;
}

/* ---------------- Unified Search Card ---------------- */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--surface) !important;
    border: 1px solid var(--line) !important;
    border-radius: var(--radius) !important;
    box-shadow: var(--shadow-md) !important;
    padding: 1.05rem 1.1rem 1rem !important;
}

textarea {
    direction: rtl !important;
    text-align: right !important;
    font-size: 1.06rem !important;
    line-height: 1.85 !important;
    color: var(--ink) !important;
    caret-color: var(--accent) !important;
    background: #ffffff !important;
}

textarea::placeholder { color: #94a3b8 !important; }

div[data-testid="stTextArea"] [data-baseweb="textarea"],
div[data-testid="stTextArea"] div:has(> textarea) {
    background: #ffffff !important;
    border: 1.5px solid var(--line) !important;
    border-radius: 12px !important;
    transition: border-color 0.16s, box-shadow 0.16s;
}

div[data-testid="stTextArea"] [data-baseweb="textarea"]:focus-within,
div[data-testid="stTextArea"] div:has(> textarea):focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3.5px rgba(14, 116, 144, 0.11) !important;
}

div[data-testid="stTextArea"] div:focus-within > textarea { outline: none !important; }

div[data-testid="stTextInput"] input {
    direction: rtl !important;
    text-align: right !important;
    background: var(--surface) !important;
    color: var(--ink) !important;
    border: 1px solid var(--line-strong) !important;
    border-radius: 10px !important;
}

div[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background: var(--soft) !important;
    border: 1px solid var(--line) !important;
    border-radius: 10px !important;
    color: var(--ink) !important;
}

div[data-testid="stSelectbox"] [data-baseweb="select"] span,
div[data-testid="stSelectbox"] [data-baseweb="select"] input {
    color: var(--ink) !important;
}

[data-testid="stWidgetLabel"] p {
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    color: var(--muted) !important;
}

/* Dropdown popovers (dark-theme safe) */
[data-baseweb="popover"],
[role="listbox"] {
    background: #ffffff !important;
    color: var(--ink) !important;
    border: 1px solid var(--line) !important;
    border-radius: 10px !important;
}

[role="option"] {
    direction: rtl !important;
    text-align: right !important;
    color: var(--ink) !important;
}

[role="option"]:hover,
[aria-selected="true"][role="option"] {
    background: var(--accent-soft) !important;
    color: var(--accent) !important;
}

/* ---------------- Buttons ---------------- */
.stButton button,
.stDownloadButton button,
[data-testid="stPopover"] button {
    border-radius: 11px !important;
    border: 1px solid var(--line) !important;
    background: var(--surface) !important;
    color: var(--ink-2) !important;
    min-height: 42px !important;
    font-weight: 500 !important;
    transition: all 0.15s ease !important;
}

.stButton button p,
.stDownloadButton button p,
[data-testid="stPopover"] button p {
    font-size: 0.88rem !important;
}

.stButton button:hover,
.stDownloadButton button:hover,
[data-testid="stPopover"] button:hover {
    border-color: var(--accent-border) !important;
    background: var(--accent-soft) !important;
    color: var(--accent) !important;
}

.stButton button[kind="primary"] {
    background: var(--accent) !important;
    border-color: var(--accent) !important;
    color: #ffffff !important;
    min-height: 48px !important;
    box-shadow: 0 8px 18px -10px rgba(14, 116, 144, 0.75) !important;
}

.stButton button[kind="primary"] p {
    font-size: 0.96rem !important;
    font-weight: 600 !important;
    color: #ffffff !important;
}

.stButton button[kind="primary"]:hover {
    background: var(--accent-hover) !important;
    border-color: var(--accent-hover) !important;
    color: #ffffff !important;
}

[class*="st-key-ex_"] button {
    border-radius: 999px !important;
    min-height: 38px !important;
    background: var(--surface) !important;
    border-color: var(--line) !important;
    box-shadow: var(--shadow-sm);
}

[class*="st-key-ex_"] button p {
    font-size: 0.83rem !important;
    color: var(--ink-2) !important;
}

[class*="st-key-hist_"] button {
    border-radius: 999px !important;
    min-height: 34px !important;
    background: var(--soft) !important;
    border-color: transparent !important;
}

[class*="st-key-hist_"] button p {
    font-size: 0.78rem !important;
    color: var(--muted) !important;
}

.mj-mini-label {
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--muted);
    margin: 1rem 0 0.45rem;
}

/* Popover copy box */
[data-testid="stPopoverBody"] {
    background: #ffffff !important;
    border: 1px solid var(--line) !important;
    border-radius: 12px !important;
    color: var(--ink) !important;
}

[data-testid="stPopoverBody"] pre,
[data-testid="stPopoverBody"] code {
    direction: rtl !important;
    text-align: right !important;
    font-family: 'IBM Plex Sans Arabic', Tahoma, sans-serif !important;
    white-space: pre-wrap !important;
    padding-right: 2.6rem !important;
    font-size: 0.92rem !important;
    line-height: 1.85 !important;
    background: var(--soft) !important;
    color: var(--ink) !important;
}

/* ---------------- Answer Card ---------------- */
.mj-answer {
    background: var(--surface);
    border: 1px solid var(--line);
    border-top: 3.5px solid var(--accent);
    border-radius: var(--radius);
    box-shadow: var(--shadow-md);
    overflow: hidden;
    margin-top: 1.15rem;
    animation: mjIn 0.24s ease-out;
}

@keyframes mjIn {
    from { opacity: 0; transform: translateY(7px); }
    to { opacity: 1; transform: translateY(0); }
}
@media (prefers-reduced-motion: reduce) { .mj-answer { animation: none; } }

.mj-ans-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    padding: 0.78rem 1.3rem;
    border-bottom: 1px solid var(--line);
    background: #fafcfd;
}

.mj-chip {
    display: inline-flex;
    align-items: center;
    background: var(--accent-soft);
    border: 1px solid var(--accent-border);
    color: var(--accent);
    border-radius: 999px;
    padding: 0.14rem 0.72rem;
    font-size: 0.79rem;
    font-weight: 600;
}

.mj-ans-tag {
    font-size: 0.76rem;
    color: var(--muted);
}

.mj-matched {
    padding: 0.75rem 1.3rem 0;
    font-size: 0.84rem;
    color: var(--muted);
    line-height: 1.65;
}

.mj-matched b {
    color: var(--ink-2);
    font-weight: 600;
}

.mj-ans-body {
    padding: 0.85rem 1.3rem 1.35rem;
    font-size: 1.17rem;
    line-height: 2.08;
    color: var(--ink);
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

.mj-src-bar {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1px;
    background: var(--line);
    border-top: 1px solid var(--line);
}

.mj-src-item {
    background: var(--soft);
    padding: 0.7rem 1.15rem;
}

.mj-src-item small {
    display: block;
    font-size: 0.72rem;
    color: var(--muted);
    margin-bottom: 0.1rem;
}

.mj-src-item b {
    font-size: 0.89rem;
    font-weight: 600;
    color: var(--ink);
}

.mj-soft-note {
    padding: 0.65rem 1.25rem;
    background: var(--warn-bg);
    border-top: 1px solid var(--warn-border);
    color: var(--warn-ink);
    font-size: 0.82rem;
    line-height: 1.65;
}

.mj-fb-thanks {
    font-size: 0.82rem;
    color: var(--ok);
    background: var(--ok-soft);
    border: 1px solid #a7f3d0;
    border-radius: 10px;
    padding: 0.48rem 0.85rem;
    text-align: center;
    margin-top: 0.4rem;
}

.mj-fb-retry {
    font-size: 0.82rem;
    color: var(--warn-ink);
    background: var(--warn-bg);
    border: 1px solid var(--warn-border);
    border-radius: 10px;
    padding: 0.48rem 0.85rem;
    text-align: center;
    margin-top: 0.4rem;
}

/* ---------------- Related Expanders ---------------- */
.mj-section {
    font-size: 0.93rem;
    font-weight: 700;
    color: var(--ink);
    margin: 1.4rem 0 0.55rem;
}

div[data-testid="stExpander"] details {
    background: var(--surface) !important;
    border: 1px solid var(--line) !important;
    border-radius: 12px !important;
    box-shadow: var(--shadow-sm);
    margin-bottom: 0.45rem;
}

div[data-testid="stExpander"] summary {
    direction: rtl !important;
    text-align: right !important;
    background: var(--surface) !important;
    color: var(--ink) !important;
    font-size: 0.89rem !important;
    font-weight: 600 !important;
    padding: 0.78rem 1rem !important;
}

div[data-testid="stExpander"] summary:hover {
    background: #f8fafc !important;
    color: var(--accent) !important;
}

.mj-rel-q {
    font-size: 0.84rem;
    color: var(--muted);
    margin-bottom: 0.45rem;
    line-height: 1.65;
}

.mj-rel-a {
    font-size: 1rem;
    color: var(--ink);
    line-height: 1.98;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    margin-bottom: 0.65rem;
}

.mj-rel-src {
    font-size: 0.78rem;
    color: var(--muted);
    padding-top: 0.5rem;
    border-top: 1px solid var(--line);
}

/* ---------------- About & Technical ---------------- */
.mj-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    gap: 0.6rem;
    margin: 0.5rem 0 0.75rem;
}

.mj-stat {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    box-shadow: var(--shadow-sm);
}

.mj-stat small {
    display: block;
    font-size: 0.74rem;
    color: var(--muted);
    margin-bottom: 0.2rem;
}

.mj-stat b {
    font-size: 1.32rem;
    font-weight: 700;
    color: var(--ink);
    direction: ltr;
    unicode-bidi: isolate;
}

.mj-steps {
    display: grid;
    gap: 0.55rem;
}

.mj-step {
    display: flex;
    align-items: flex-start;
    gap: 0.85rem;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 0.85rem 1rem;
}

.mj-step em {
    font-style: normal;
    width: 28px;
    height: 28px;
    flex: none;
    border-radius: 9px;
    background: var(--accent-soft);
    color: var(--accent);
    display: grid;
    place-items: center;
    font-weight: 700;
    font-size: 0.82rem;
}

.mj-step strong { display: block; font-size: 0.9rem; color: var(--ink); }
.mj-step small { display: block; font-size: 0.8rem; color: var(--muted); margin-top: 0.1rem; line-height: 1.6; }

.mj-bar {
    display: grid;
    grid-template-columns: minmax(140px, 215px) 1fr 52px;
    gap: 0.7rem;
    align-items: center;
    font-size: 0.82rem;
    margin: 0.48rem 0;
    color: var(--ink-2);
}

.mj-bar span {
    height: 8px;
    background: var(--soft);
    border-radius: 99px;
    overflow: hidden;
}

.mj-bar i { display: block; height: 100%; background: #94a3b8; border-radius: 99px; }
.mj-bar.on i { background: var(--accent); }
.mj-bar b { direction: ltr; text-align: left; font-weight: 600; color: var(--ink); }

.mj-scroll {
    direction: ltr;
    overflow-x: auto;
    border: 1px solid var(--line);
    border-radius: 10px;
    background: var(--surface);
    margin: 0.55rem 0 0.7rem;
}

.mj-scroll table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.8rem;
    direction: ltr;
    margin: 0;
}

.mj-scroll th, .mj-scroll td {
    padding: 0.48rem 0.68rem;
    text-align: left;
    border-bottom: 1px solid var(--line);
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
}

.mj-scroll th { background: var(--soft); color: var(--muted); font-weight: 600; }
.mj-scroll tr:last-child td { border-bottom: 0; }

.mj-note {
    font-size: 0.84rem;
    color: var(--muted);
    line-height: 1.85;
}

.mj-foot {
    margin-top: 2.5rem;
    padding-top: 1rem;
    border-top: 1px solid var(--line);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    font-size: 0.78rem;
    color: var(--muted);
}

.mj-foot a {
    color: var(--accent);
    text-decoration: none;
    font-weight: 600;
}

@media (max-width: 640px) {
    .block-container { padding: 1.15rem 0.9rem 2.2rem !important; }
    .mj-src-bar { grid-template-columns: 1fr; }
    .mj-ans-body { font-size: 1.04rem; }
    .mj-bar { grid-template-columns: minmax(110px, 145px) 1fr 48px; }
}
</style>
"""


# =====================================================================
# UI Components
# =====================================================================


def render_topbar(slot, state: str, label: str) -> None:
    slot.html(
        '<div class="mj-top">'
        '  <div class="mj-brand">'
        f'    <div class="mj-logo">{escape(BRAND.replace("ُ", "")[:1])}</div>'
        f'    <div><b>{escape(BRAND)}</b><small>{escape(TAGLINE)}</small></div>'
        '  </div>'
        '  <div class="mj-top-meta">'
        f'    <span class="mj-status {state}" role="status"><i></i>{escape(label)}</span>'
        f'    <a class="mj-link" href="{GITHUB_URL}" target="_blank" rel="noopener">GitHub</a>'
        '  </div>'
        '</div>'
    )


def render_stat_grid(items) -> None:
    cells = "".join(
        f'<div class="mj-stat"><small>{escape(k)}</small><b>{escape(str(v))}</b></div>'
        for k, v in items
    )
    st.html(f'<div class="mj-grid">{cells}</div>')


def render_answer_card(best: dict, intent: str, multi_company: bool) -> None:
    source_html = "".join(
        f'<div class="mj-src-item"><small>{label}</small><b>{ar(best[key])}</b></div>'
        for label, key in (("الشركة", "company"), ("المجال", "domain"), ("الدولة", "country"))
    )
    warn_html = ""
    if multi_company:
        warn_html = (
            '<div class="mj-soft-note">'
            'توجد إجابات أخرى بالأسفل من شركات مختلفة — إذا كنت تبحث عن شركة معيّنة، اختر <b>الدولة</b> أو <b>الشركة</b> بالأعلى لدقة أكبر.'
            '</div>'
        )
    st.html(
        '<div class="mj-answer">'
        '  <div class="mj-ans-head">'
        f'    <span class="mj-chip">{ar(intent)}</span>'
        '    <span class="mj-ans-tag">إجابة من قاعدة المعرفة</span>'
        '  </div>'
        f'  <div class="mj-matched"><b>أقرب سؤال مطابق:</b> {escape(str(best["question"]))}</div>'
        f'  <div class="mj-ans-body">{escape(str(best["answer"]))}</div>'
        f'  <div class="mj-src-bar">{source_html}</div>'
        f'  {warn_html}'
        '</div>'
    )


def render_related_body(item: dict) -> None:
    st.html(
        f'<div class="mj-rel-q"><b>السؤال:</b> {escape(str(item["question"]))}</div>'
        f'<div class="mj-rel-a">{escape(str(item["answer"]))}</div>'
        f'<div class="mj-rel-src">{ar(item["company"])} · {ar(item["domain"])} · {ar(item["country"])}</div>'
    )


def render_tech_details(record: dict) -> None:
    results = record["results"]
    best = results[0]
    meta = record["meta"]

    render_stat_grid([
        ("الزمن", f'{record["elapsed_ms"]:.0f} ms'),
        ("E5", f'{float(best["e5_score"]):.4f}'),
        ("Final", f'{float(best["final_score"]):.4f}'),
        ("Intent match", "نعم" if best.get("intent_match") else "لا"),
    ])

    scope_info = (
        f'Filtered pool: {meta["matched_candidates"]} / {meta["pool_k"]}'
        if meta["filtered_active"]
        else f'Global FAISS Top {meta["pool_k"]}'
    )
    st.caption(f'Predicted intent: {record["intent"]}  |  {scope_info}')

    rows = "".join(
        f'<tr><td>#{int(r["rerank_rank"])}</td><td>#{int(r["rank"])}</td>'
        f'<td>{float(r["e5_score"]):.4f}</td>'
        f'<td>+{float(r["final_score"]) - float(r["e5_score"]):.3f}</td>'
        f'<td>{float(r["final_score"]):.4f}</td>'
        f'<td dir="auto">{ar(r["company"])}</td>'
        f'<td>{escape(str(r["id"]))}</td></tr>'
        for r in results
    )
    st.html(
        '<div class="mj-scroll"><table><thead>'
        '<tr><th>Final</th><th>FAISS</th><th>E5</th><th>Bonus</th><th>Score</th><th>Company</th><th>ID</th></tr>'
        f'</thead><tbody>{rows}</tbody></table></div>'
    )

    st.download_button(
        "تحميل النتيجة كملف JSON",
        data=build_export_payload(record).encode("utf-8"),
        file_name="faq_rag_result.json",
        mime="application/json",
        icon=":material/download:",
        use_container_width=True,
    )


def render_about_tab(metadata: pd.DataFrame, stats: list) -> None:
    st.html('<p class="mj-section">ما هو مُجيب؟</p>')
    st.html(
        '<p class="mj-note">مساعد للأسئلة الشائعة بالعربية يعتمد على الاسترجاع المباشر من قاعدة معرفة جاهزة. '
        'لا يؤلّف إجابات من عنده؛ بل يعرض أقرب إجابة موثّقة مع ذكر الشركة والدولة والمجال.</p>'
    )

    st.html('<p class="mj-section">حجم قاعدة المعرفة</p>')
    render_stat_grid(stats)

    steps = (
        ("يفهم نوع سؤالك", "يصنّف السؤال تلقائياً (مثلاً: إلغاء، ترقية، فاتورة، أو مشكلة فنية) عبر TF-IDF + LinearSVC."),
        ("يبحث عن المعنى", f"يحوّل سؤالك لتمثيل رقمي بنموذج {EMBEDDING_MODEL} ويبحث داخل فهرس FAISS."),
        ("يعيد الترتيب بدقة", f"يعطي أفضلية بسيطة للأسئلة المطابقة لنفس نوع طلبك (alpha = {RERANK_ALPHA})."),
    )
    st.html('<p class="mj-section">كيف يعمل باختصار؟</p>')
    st.html(
        '<div class="mj-steps">'
        + "".join(
            f'<div class="mj-step"><em>{n}</em><div><strong>{escape(title)}</strong><small>{escape(desc)}</small></div></div>'
            for n, (title, desc) in enumerate(steps, 1)
        )
        + '</div>'
    )

    st.html('<p class="mj-section">تصفّح الأسئلة المتاحة</p>')
    c1, c2 = st.columns([1, 1.6])
    browse_country = c1.selectbox(
        "الدولة",
        options=[ALL_OPTION] + sorted(metadata["country"].dropna().astype(str).unique().tolist()),
        format_func=lambda v: "الكل" if v == ALL_OPTION else ar_raw(v),
        key="browse_country",
    )
    browse_text = c2.text_input(
        "ابحث بكلمة",
        placeholder="مثلاً: استرجاع، باقة، كهرباء...",
        key="browse_text",
    )
    view_df = metadata if browse_country == ALL_OPTION else metadata[metadata["country"].astype(str) == browse_country]
    if browse_text.strip():
        needle = browse_text.strip()
        mask = pd.Series(False, index=view_df.index)
        for col in ("question", "answer", "company"):
            if col in view_df.columns:
                mask = mask | view_df[col].astype(str).str.contains(needle, case=False, regex=False, na=False)
        view_df = view_df[mask]

    cols = [c for c in ("company", "domain", "country", "question", "answer") if c in view_df.columns]
    if cols:
        shown = view_df[cols].head(100).copy()
        for col in ("domain", "country"):
            if col in shown.columns:
                shown[col] = shown[col].map(ar_raw)
        shown = shown.rename(columns={
            "company": "الشركة", "domain": "المجال", "country": "الدولة",
            "question": "السؤال", "answer": "الإجابة",
        })
        st.caption(f"عرض {len(shown):,} من أصل {len(view_df):,} سؤال ومقطع.")
        st.dataframe(shown, use_container_width=True, hide_index=True, height=300)

    with st.expander("نتائج التقييم المرجعية وحدود النظام"):
        render_stat_grid(CLASSIFIER_METRICS)
        bars = "".join(
            f'<div class="mj-bar {"on" if on else ""}"><div>{escape(name)}</div>'
            f'<span><i style="width:{val}%"></i></span><b>{val}%</b></div>'
            for name, val, on in INTENT_ALIGNMENT
        )
        st.html(
            f'<p class="mj-section" style="margin-top:.8rem">تطابق النية في أول 3 نتائج غير مكررة</p>{bars}'
            '<p class="mj-note">أرقام مرجعية ثابتة من دفتر التقييم في المستودع (ليست قياسات حية)، وتقيس تطابق نوع الطلب فقط.</p>'
        )
        st.html(
            '<p class="mj-section" style="margin-top:.8rem">ملاحظات وحدود</p>'
            '<p class="mj-note">• الإجابات منقولة كما هي من قاعدة المعرفة دون توليد نص جديد.<br>'
            '• لا يوجد حد أدنى للتشابه، لذلك قد تظهر أقرب نتيجة حتى لو كان السؤال خارج الموضوع.<br>'
            '• كل سؤال يُعالج مستقلاً دون تذكّر تفاصيل الأسئلة السابقة.<br>'
            f'• عند اختيار دولة أو شركة، يُبحث ضمن أقرب {FILTER_POOL_K} مرشح دلالي قبل إعادة الترتيب.</p>'
        )


def render_footer() -> None:
    st.html(
        f'<div class="mj-foot"><span>{escape(BRAND)} · إجابات موثّقة من قاعدة المعرفة</span>'
        f'<a href="{GITHUB_URL}" target="_blank" rel="noopener">GitHub</a></div>'
    )


# =====================================================================
# Model Loading & Search Logic
# =====================================================================


def resolve_artifact(filename: str) -> str:
    """Use the local artifact when available, otherwise download it from Hugging Face."""
    local_path = BASE_DIR / filename
    if local_path.exists():
        return str(local_path)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=HF_REPO_ID, filename=filename, repo_type="model")


@st.cache_resource(show_spinner=False)
def load_system():
    metadata_path = resolve_artifact("data/train_chunks_metadata_v2.parquet")
    classifier = ArabicFAQIntentClassifier(
        model_path=resolve_artifact("models/intent_classifier.joblib")
    )
    retriever = ArabicFAQRetriever(
        faiss_path=resolve_artifact("data/train_chunks.faiss"),
        metadata_path=metadata_path,
        model_name=EMBEDDING_MODEL,
        device="cpu",
    )
    reranker = IntentAwareReranker(alpha=RERANK_ALPHA)
    return classifier, retriever, reranker


@st.cache_data(show_spinner=False)
def knowledge_base_stats(_metadata: pd.DataFrame) -> list:
    return [
        ("مقطع مفهرس", f"{len(_metadata):,}"),
        ("شركة", f"{_metadata['company'].nunique():,}"),
        ("مجال", f"{_metadata['domain'].nunique():,}"),
        ("دولة", f"{_metadata['country'].nunique():,}"),
    ]


@st.cache_data(show_spinner=False)
def build_company_labels(_metadata: pd.DataFrame) -> dict:
    labels = {}
    if "company" not in _metadata.columns or "domain" not in _metadata.columns:
        return labels
    valid = _metadata[["company", "domain"]].dropna(subset=["company", "domain"])
    if valid.empty:
        return labels
    valid = valid.assign(_company_key=valid["company"].astype(str))
    grouped = valid.groupby("_company_key")["domain"].unique()
    for comp, doms in grouped.items():
        dom_list = list(dict.fromkeys(ar_raw(d) for d in doms[:2]))
        suffix = f" ({'، '.join(dom_list)})" if dom_list else ""
        labels[comp] = f"{ar_raw(comp)}{suffix}"
    return labels


def run_search(question: str, country: str, company: str):
    intent = classifier.predict(question)
    filtered_active = (country != ALL_OPTION) or (company != ALL_OPTION)
    pool_k = min(len(retriever.metadata), max(RETRIEVAL_TOP_K, FILTER_POOL_K)) if filtered_active else RETRIEVAL_TOP_K

    candidates = retriever.search(question, top_k=pool_k)
    if filtered_active:
        candidates = [
            c for c in candidates
            if (country == ALL_OPTION or str(c.get("country", "")) == country)
            and (company == ALL_OPTION or str(c.get("company", "")) == company)
        ]

    if not candidates:
        results = []
    else:
        results = reranker.rerank(
            candidates,
            predicted_intent=intent,
            top_k=min(FINAL_TOP_K, len(candidates)),
        )

    meta = {
        "filtered_active": filtered_active,
        "pool_k": pool_k,
        "matched_candidates": len(candidates),
        "country": country,
        "company": company,
    }
    return intent, results, meta


def build_export_payload(record: dict) -> str:
    payload = {
        "question": record["question"],
        "predicted_intent": record["intent"],
        "predicted_intent_ar": ar_raw(record["intent"]),
        "latency_ms": round(float(record["elapsed_ms"]), 2),
        "filters": {
            "country": None if record["meta"]["country"] == ALL_OPTION else record["meta"]["country"],
            "company": None if record["meta"]["company"] == ALL_OPTION else record["meta"]["company"],
        },
        "results": [
            {
                "rerank_rank": int(r["rerank_rank"]),
                "faiss_rank": int(r["rank"]),
                "id": str(r["id"]),
                "chunk_idx": int(r["chunk_idx"]),
                "question": str(r["question"]),
                "answer": str(r["answer"]),
                "company": str(r["company"]),
                "domain": str(r["domain"]),
                "country": str(r["country"]),
                "e5_score": round(float(r["e5_score"]), 6),
                "final_score": round(float(r["final_score"]), 6),
                "intent_match": bool(r.get("intent_match", False)),
            }
            for r in record["results"]
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


# =====================================================================
# Session State & Callbacks
# =====================================================================


def init_state() -> None:
    st.session_state.setdefault("question", "")
    st.session_state.setdefault("flt_country", ALL_OPTION)
    st.session_state.setdefault("flt_company", ALL_OPTION)
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("feedback_choice", None)


def apply_query(text: str) -> None:
    st.session_state.question = text
    st.session_state.run_now = True


def clear_query() -> None:
    st.session_state.question = ""
    st.session_state.pop("search_result", None)
    st.session_state.feedback_choice = None


def on_country_change() -> None:
    st.session_state.flt_company = ALL_OPTION
    if st.session_state.get("question", "").strip():
        st.session_state.run_now = True


def on_company_change() -> None:
    if st.session_state.get("question", "").strip():
        st.session_state.run_now = True


def set_feedback(choice: str) -> None:
    st.session_state.feedback_choice = choice


def push_history(text: str) -> None:
    items = [h for h in st.session_state.get("history", []) if h != text]
    st.session_state.history = ([text] + items)[:MAX_HISTORY]


def show_error(message: str, error: Exception) -> None:
    st.error(message, icon=":material/error:")
    with st.expander("التفاصيل التقنية"):
        st.code(f"{type(error).__name__}: {error}", language=None)


# =====================================================================
# App Bootstrap
# =====================================================================

st.set_page_config(
    page_title=f"{BRAND} | {TAGLINE}",
    page_icon="💬",
    layout="centered",
)
st.html(CSS)
init_state()

topbar_slot = st.empty()
render_topbar(topbar_slot, "busy", "جاري التحميل")

try:
    with st.spinner("جاري تجهيز المساعد... قد يستغرق التشغيل الأول دقيقة تقريباً."):
        classifier, retriever, reranker = load_system()
except Exception as err:
    render_topbar(topbar_slot, "down", "غير متاح")
    show_error("تعذّر تحميل النظام. حاول إعادة تحميل الصفحة.", err)
    st.stop()

metadata = retriever.metadata
company_labels = build_company_labels(metadata)
render_topbar(topbar_slot, "ready", "جاهز")

search_tab, about_tab = st.tabs([":material/search: البحث", ":material/info: عن النظام"])

# =====================================================================
# TAB 1: Effortless Search
# =====================================================================

with search_tab:
    st.html(
        '<div class="mj-greet">'
        '  <h1>كيف يمكننا مساعدتك اليوم؟</h1>'
        '  <p>اكتب سؤالك ببساطة وسنعرض لك أقرب إجابة موثّقة من قاعدة المعرفة.</p>'
        '</div>'
    )

    with st.container(border=True, key="search_card"):
        question = st.text_area(
            "سؤالك",
            key="question",
            height=96,
            label_visibility="collapsed",
            placeholder="مثلاً: كيف أسترجع مبلغاً بعد فشل عملية الدفع؟",
        )

        # Two simple optional filters (prevents mixing answers from different countries/companies)
        country_opts = [ALL_OPTION] + sorted(metadata["country"].dropna().astype(str).unique().tolist())
        if st.session_state.flt_country not in country_opts:
            st.session_state.flt_country = ALL_OPTION

        f_col1, f_col2 = st.columns(2, gap="small")
        sel_country = f_col1.selectbox(
            "الدولة (اختياري)",
            options=country_opts,
            format_func=lambda v: "كل الدول" if v == ALL_OPTION else ar_raw(v),
            key="flt_country",
            on_change=on_country_change,
        )

        comp_df = metadata if sel_country == ALL_OPTION else metadata[metadata["country"].astype(str) == sel_country]
        company_opts = [ALL_OPTION] + sorted(comp_df["company"].dropna().astype(str).unique().tolist())
        if st.session_state.flt_company not in company_opts:
            st.session_state.flt_company = ALL_OPTION

        sel_company = f_col2.selectbox(
            "الشركة (اختياري)",
            options=company_opts,
            format_func=lambda v: "كل الشركات" if v == ALL_OPTION else company_labels.get(v, ar_raw(v)),
            key="flt_company",
            on_change=on_company_change,
        )

        if question.strip():
            b1, b2 = st.columns([3.5, 1], gap="small")
            search_clicked = b1.button(
                "ابحث عن الإجابة",
                key="btn_search",
                type="primary",
                icon=":material/search:",
                use_container_width=True,
            )
            b2.button(
                "مسح",
                key="btn_clear",
                on_click=clear_query,
                use_container_width=True,
            )
        else:
            search_clicked = st.button(
                "ابحث عن الإجابة",
                key="btn_search",
                type="primary",
                icon=":material/search:",
                use_container_width=True,
            )

    # Clear 2x2 quick example pills (no truncation)
    st.html('<div class="mj-mini-label">أو جرّب أحد هذه الأسئلة:</div>')
    row1 = st.columns(2, gap="small")
    row2 = st.columns(2, gap="small")
    for idx, (col, ex_text) in enumerate(zip(row1 + row2, EXAMPLES)):
        col.button(
            ex_text,
            key=f"ex_{idx}",
            on_click=apply_query,
            args=(ex_text,),
            use_container_width=True,
        )

    # Quiet recent searches strip (shown only after the user searches)
    history = st.session_state.get("history", [])
    if history:
        st.html('<div class="mj-mini-label">أسئلتك الأخيرة:</div>')
        h_cols = st.columns(len(history), gap="small")
        for idx, (col, h_text) in enumerate(zip(h_cols, history)):
            col.button(
                clean_line(h_text, 26),
                key=f"hist_{idx}",
                on_click=apply_query,
                args=(h_text,),
                use_container_width=True,
                help=h_text,
            )

    # Run search
    if search_clicked or st.session_state.pop("run_now", False):
        cleaned_q = question.strip()
        st.session_state.pop("search_result", None)
        st.session_state.feedback_choice = None
        if not cleaned_q:
            st.warning("اكتب سؤالك أولاً أو اختر سؤالاً من الأمثلة بالأعلى.", icon=":material/edit:")
        else:
            try:
                with st.spinner("جاري البحث عن أفضل إجابة..."):
                    t0 = perf_counter()
                    intent, results, meta = run_search(cleaned_q, sel_country, sel_company)
                    elapsed_ms = (perf_counter() - t0) * 1000.0
                st.session_state.search_result = {
                    "question": cleaned_q,
                    "intent": intent,
                    "results": results,
                    "elapsed_ms": elapsed_ms,
                    "meta": meta,
                }
                push_history(cleaned_q)
            except Exception as err:
                show_error("تعذّر تنفيذ البحث. حاول مرة أخرى.", err)

    # Show result matching the current question
    record = st.session_state.get("search_result")
    if record and record["question"] == question.strip():
        results = record["results"]
        if not results:
            if record["meta"]["filtered_active"]:
                st.info(
                    "لم نجد إجابة مطابقة للدولة أو الشركة المختارة. جرّب اختيار «كل الدول» أو «كل الشركات».",
                    icon=":material/search_off:",
                )
            else:
                st.info("لم نجد إجابة مناسبة. جرّب صياغة سؤالك بكلمات مختلفة.", icon=":material/search_off:")
        else:
            best = results[0]
            multi_company = len({str(r["company"]) for r in results}) > 1
            render_answer_card(best, record["intent"], multi_company=multi_company)

            st.write("")
            a1, a2 = st.columns(2, gap="small")
            with a1:
                with st.popover("نسخ الإجابة", icon=":material/content_copy:", use_container_width=True):
                    st.caption("اضغط أيقونة النسخ في الزاوية:")
                    st.code(str(best["answer"]), language=None)
            with a2:
                st.button(
                    "سؤال جديد",
                    key="btn_new_q",
                    icon=":material/refresh:",
                    on_click=clear_query,
                    use_container_width=True,
                )

            # Simple helpfulness check
            fb = st.session_state.get("feedback_choice")
            if fb == "yes":
                st.html('<div class="mj-fb-thanks">شكراً لك! يسعدنا أن الإجابة أفادتك.</div>')
            elif fb == "no":
                st.html('<div class="mj-fb-retry">جرّب تحديد الدولة أو الشركة بالأعلى، أو إعادة صياغة السؤال بكلمات أقرب.</div>')
            else:
                fb_lbl, fb_yes, fb_no = st.columns([2, 1, 1], gap="small")
                fb_lbl.html('<div style="font-size:.82rem;color:#64748b;padding:.55rem 0;">هل كانت الإجابة مفيدة؟</div>')
                fb_yes.button("نعم", key="fb_yes", icon=":material/thumb_up:", on_click=set_feedback, args=("yes",), use_container_width=True)
                fb_no.button("لا", key="fb_no", icon=":material/thumb_down:", on_click=set_feedback, args=("no",), use_container_width=True)

            # Related answers (never duplicating #1)
            others = results[1:]
            if others:
                st.html('<p class="mj-section">إجابات أخرى مشابهة</p>')
                for item in others:
                    title = f"{clean_line(item['question'], 66)} — {ar_raw(item['company'])}"
                    with st.expander(title):
                        render_related_body(item)

            # Technical details quietly tucked away for developers
            st.write("")
            with st.expander("تفاصيل تقنية (للمطوّرين)", icon=":material/code:"):
                render_tech_details(record)

# =====================================================================
# TAB 2: About & Simple Browse
# =====================================================================

with about_tab:
    render_about_tab(metadata, knowledge_base_stats(metadata))

render_footer()
