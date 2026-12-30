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
FILTER_POOL_K = 150
RERANK_ALPHA = 0.03
MAX_HISTORY = 6
ALL_OPTION = "__ALL__"

BRAND = "مُجيب"  # change to your client's brand name
TAGLINE = "منصة الاسترجاع الدلالي لخدمة العملاء"
GITHUB_URL = "https://github.com/AbdelrhmanAkl/Arabic-FAQ-RAG"

EXAMPLES = [
    ("حسابات", "أريد إغلاق حسابي"),
    ("باقات", "كيف أرقّي باقتي؟"),
    ("أعطال", "انقطعت الكهرباء عن منزلي"),
    ("استرجاع", "كيف أسترجع مبلغاً بعد فشل الدفع؟"),
]

# Offline benchmark figures from notebooks/Arabic_FAQ_RAG.ipynb (steps 7F & 7I), 500 test queries.
# Fixed reference evaluation numbers — update them if you re-evaluate.
CLASSIFIER_METRICS = (
    ("دقة مصنّف النوايا", "89.6%"),
    ("Macro F1", "89.5%"),
    ("أسئلة الاختبار", "500"),
)
INTENT_ALIGNMENT = (
    ("E5 فقط", 46.6, False),
    ("E5 + BGE Reranker", 47.6, False),
    ("E5 + النية المتوقعة (النظام الحالي)", 79.8, True),
    ("E5 + النية الصحيحة (الحد الأعلى)", 85.2, False),
)

# =====================================================================
# Arabic Taxonomy & Helpers
# =====================================================================

INTENTS = {
    "account or subscription management (upgrade, renewal, closing)": "إدارة الحساب أو الاشتراك",
    "availability, coverage or delivery time": "التوفر والتغطية ومواعيد التوصيل",
    "billing dispute or a charge on the account": "اعتراض على فاتورة أو خصم",
    "comparison between two products or plans": "مقارنة بين منتجين أو باقتين",
    "policy (refund, cancellation, warranty, exchange)": "السياسات: الاسترجاع والإلغاء والضمان",
    "pricing or fees": "الأسعار والرسوم",
    "product or plan details (specs, what is included)": "تفاصيل المنتج أو الباقة",
    "troubleshooting a problem with the product or service": "حل مشكلة في الخدمة",
}

INTENT_CODES = {
    "account or subscription management (upgrade, renewal, closing)": "ACC",
    "availability, coverage or delivery time": "COV",
    "billing dispute or a charge on the account": "BIL",
    "comparison between two products or plans": "CMP",
    "policy (refund, cancellation, warranty, exchange)": "POL",
    "pricing or fees": "PRC",
    "product or plan details (specs, what is included)": "PRD",
    "troubleshooting a problem with the product or service": "FIX",
}

DOMAINS = {
    "airline": "طيران",
    "car insurance": "تأمين سيارات",
    "courier / parcel delivery": "شحن وتوصيل الطرود",
    "e-commerce marketplace": "تجارة إلكترونية",
    "electricity utility": "مرافق الكهرباء",
    "food delivery app": "تطبيق توصيل طعام",
    "furniture store": "متجر أثاث",
    "gym / fitness club chain": "نوادٍ رياضية",
    "health insurance": "تأمين صحي",
    "hotel chain": "فنادق",
    "internet service provider": "مزود إنترنت",
    "mobile wallet / payments app": "محفظة ومدفوعات إلكترونية",
    "online electronics store": "متجر إلكترونيات",
    "private hospital group": "مستشفيات خاصة",
    "retail bank": "بنك تجزئة",
    "ride-hailing app": "تطبيق نقل الركاب",
    "streaming service": "خدمة بث",
    "telecom / mobile network": "اتصالات",
    "water utility": "مرافق المياه",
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

_ALL_LABELS = {**INTENTS, **DOMAINS, **COUNTRIES}


def ar_raw(value) -> str:
    """Plain Arabic label when known (safe for native Streamlit widgets)."""
    text = str(value)
    return _ALL_LABELS.get(text, text)


def ar(value) -> str:
    """HTML-escaped Arabic label when known."""
    return escape(ar_raw(value))


def clean_line(text: str, max_len: int = 86) -> str:
    """Collapse newlines/spaces and truncate cleanly for expander headers."""
    normalized = " ".join(str(text).split())
    return normalized if len(normalized) <= max_len else normalized[:max_len].rstrip() + "…"


def clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def filter_label(value: str) -> str:
    return "الكل" if value == ALL_OPTION else ar_raw(value)


# =====================================================================
# Design System CSS (Architectural Light + Midnight Navy & Royal Indigo)
# =====================================================================

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg: #f3f5f9;
    --surface: #ffffff;
    --surface-soft: #f8fafc;
    --surface-mute: #eef2f6;
    --ink: #0f172a;
    --ink-2: #334155;
    --muted: #64748b;
    --line: #e2e8f0;
    --line-strong: #cbd5e1;
    --primary: #1d4ed8;
    --primary-hover: #1e40af;
    --primary-soft: #eff6ff;
    --primary-border: #bfdbfe;
    --ok: #059669;
    --ok-soft: #ecfdf5;
    --ok-border: #a7f3d0;
    --warn: #b45309;
    --warn-soft: #fffbeb;
    --warn-border: #fde68a;
    --bad: #dc2626;
    --bad-soft: #fef2f2;
    --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04);
    --shadow-md: 0 4px 14px -4px rgba(15, 23, 42, 0.07), 0 1px 2px rgba(15, 23, 42, 0.03);
    --shadow-lg: 0 22px 45px -24px rgba(15, 23, 42, 0.45);
    --radius-sm: 10px;
    --radius-md: 14px;
    --radius-lg: 20px;
    --font-ar: 'IBM Plex Sans Arabic', Tahoma, sans-serif;
    --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;
}

/* Global canvas & typography */
html, body, .stApp, p, div, textarea, button, input, label, select, table, span, li {
    font-family: var(--font-ar);
}

.stApp {
    direction: rtl;
    background:
        radial-gradient(900px 360px at 85% -80px, rgba(37, 99, 235, 0.07), transparent 65%),
        radial-gradient(700px 320px at 10% -40px, rgba(14, 165, 233, 0.05), transparent 65%),
        var(--bg);
    color: var(--ink);
}

.block-container {
    max-width: 1220px !important;
    padding: 1.4rem 1.5rem 3rem !important;
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 2.2rem;
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stWidgetLabel"] p {
    color: inherit;
}

.mono {
    font-family: var(--font-mono) !important;
    direction: ltr;
    unicode-bidi: isolate;
}

code, pre {
    font-family: var(--font-mono) !important;
    direction: ltr;
    text-align: left;
}

/* ---------------- Hero Command Banner ---------------- */
.mj-hero {
    position: relative;
    overflow: hidden;
    border-radius: var(--radius-lg);
    padding: 1.35rem 1.75rem 1.45rem;
    margin-bottom: 1.05rem;
    color: #ffffff;
    background:
        radial-gradient(70% 130% at 8% 0%, rgba(56, 189, 248, 0.22) 0%, transparent 55%),
        radial-gradient(90% 140% at 95% 0%, rgba(37, 99, 235, 0.42) 0%, transparent 55%),
        linear-gradient(135deg, #0b1120 0%, #0f172a 52%, #172554 100%);
    border: 1px solid rgba(255, 255, 255, 0.09);
    box-shadow: var(--shadow-lg);
}

.mj-hero::before {
    content: "";
    position: absolute;
    inset: 0;
    background-image: radial-gradient(rgba(255, 255, 255, 0.11) 1px, transparent 1px);
    background-size: 22px 22px;
    mask-image: linear-gradient(to left, rgba(0, 0, 0, 0.5), transparent 72%);
    -webkit-mask-image: linear-gradient(to left, rgba(0, 0, 0, 0.5), transparent 72%);
    pointer-events: none;
}

.mj-hero-inner {
    position: relative;
    z-index: 1;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1.25rem;
    flex-wrap: wrap;
}

.mj-hero-right {
    display: flex;
    align-items: center;
    gap: 1rem;
    min-width: 260px;
}

.mj-mark {
    width: 52px;
    height: 52px;
    flex: none;
    border-radius: 15px;
    background: linear-gradient(145deg, #3b82f6 0%, #1d4ed8 55%, #0284c7 100%);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.35), 0 10px 24px -8px rgba(29, 78, 216, 0.8);
    display: grid;
    place-items: center;
    font-weight: 700;
    font-size: 1.5rem;
    color: #fff;
}

.mj-brand-row {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    flex-wrap: wrap;
}

.mj-brand-name {
    font-size: 1.45rem;
    font-weight: 700;
    letter-spacing: 0;
    line-height: 1.2;
    color: #fff;
}

.mj-version-pill {
    font-family: var(--font-mono);
    font-size: 0.68rem;
    padding: 0.14rem 0.5rem;
    border-radius: 999px;
    background: rgba(147, 197, 253, 0.16);
    border: 1px solid rgba(147, 197, 253, 0.3);
    color: #dbeafe;
    direction: ltr;
}

.mj-tagline {
    margin: 0.25rem 0 0;
    font-size: 0.9rem;
    color: #cbd5e1;
    line-height: 1.5;
}

.mj-hero-left {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 0.6rem;
}

.mj-status-row {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
}

.mj-status {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.28rem 0.8rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 500;
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.16);
    color: #f1f5f9;
}

.mj-status i {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10b981;
    box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.65);
    animation: mjPulse 2.2s infinite;
}

.mj-status.busy i {
    background: #f59e0b;
    box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.65);
}

.mj-status.down i {
    background: #ef4444;
    animation: none;
}

@keyframes mjPulse {
    0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.6); }
    70% { box-shadow: 0 0 0 7px rgba(16, 185, 129, 0); }
    100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
}

.mj-gh-link {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 500;
    color: #e2e8f0 !important;
    text-decoration: none !important;
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.14);
    transition: background 0.15s, border-color 0.15s;
}

.mj-gh-link:hover {
    background: rgba(255, 255, 255, 0.15);
    border-color: rgba(255, 255, 255, 0.28);
}

.mj-telemetry {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    flex-wrap: wrap;
}

.mj-tel-chip {
    display: inline-flex;
    align-items: baseline;
    gap: 0.35rem;
    padding: 0.26rem 0.68rem;
    border-radius: 9px;
    background: rgba(15, 23, 42, 0.52);
    border: 1px solid rgba(148, 163, 184, 0.22);
    font-size: 0.76rem;
    color: #cbd5e1;
}

.mj-tel-chip b {
    font-family: var(--font-mono);
    color: #ffffff;
    font-weight: 600;
    direction: ltr;
    unicode-bidi: isolate;
}

/* ---------------- Floating Pill Tabs ---------------- */
[data-testid="stTabs"] [role="tablist"] {
    background: var(--surface) !important;
    border: 1px solid var(--line) !important;
    border-radius: 14px !important;
    padding: 0.32rem !important;
    gap: 0.28rem !important;
    box-shadow: var(--shadow-sm);
    margin-bottom: 0.9rem !important;
    overflow-x: auto;
    border-bottom: 1px solid var(--line) !important;
}

[data-testid="stTabs"] [role="tab"] {
    border-radius: 10px !important;
    padding: 0.5rem 1.05rem !important;
    color: var(--muted) !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
    white-space: nowrap;
    border: 1px solid transparent !important;
    transition: background 0.15s, color 0.15s, border-color 0.15s;
}

[data-testid="stTabs"] [role="tab"]:hover {
    background: var(--surface-soft) !important;
    color: var(--ink) !important;
}

[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    background: var(--primary-soft) !important;
    color: var(--primary) !important;
    font-weight: 600 !important;
    border-color: var(--primary-border) !important;
}

.react-aria-SelectionIndicator,
[data-baseweb="tab-highlight"] {
    background: transparent !important;
    height: 0 !important;
}

/* ---------------- Native Bordered Containers as SaaS Cards ---------------- */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--surface) !important;
    border: 1px solid var(--line) !important;
    border-radius: var(--radius-md) !important;
    box-shadow: var(--shadow-sm) !important;
    padding: 1.05rem 1.15rem !important;
}

[class*="st-key-composer_card"] {
    box-shadow: var(--shadow-md) !important;
    border-color: var(--line-strong) !important;
}

.mj-card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.65rem;
}

.mj-card-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--ink);
    display: flex;
    align-items: center;
    gap: 0.45rem;
}

.mj-card-title i {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 3px;
    background: var(--primary);
}

.mj-card-sub {
    font-size: 0.74rem;
    color: var(--muted);
}

/* ---------------- Inputs & Textarea ---------------- */
textarea {
    direction: rtl !important;
    text-align: right !important;
    font-size: 1.03rem !important;
    line-height: 1.85 !important;
    color: var(--ink) !important;
    caret-color: var(--primary) !important;
    background: var(--surface-soft) !important;
}

textarea::placeholder {
    color: #94a3b8 !important;
}

div[data-testid="stTextArea"] [data-baseweb="textarea"],
div[data-testid="stTextArea"] div:has(> textarea) {
    background: var(--surface-soft) !important;
    border: 1.5px solid var(--line) !important;
    border-radius: 12px !important;
    transition: border-color 0.16s, box-shadow 0.16s, background 0.16s;
}

div[data-testid="stTextArea"] [data-baseweb="textarea"]:focus-within,
div[data-testid="stTextArea"] div:has(> textarea):focus-within {
    background: #ffffff !important;
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 3.5px rgba(29, 78, 216, 0.12) !important;
}

div[data-testid="stTextArea"] div:focus-within > textarea {
    outline: none !important;
    background: #ffffff !important;
}

div[data-testid="stTextInput"] input {
    direction: rtl !important;
    text-align: right !important;
    background: var(--surface-soft) !important;
    color: var(--ink) !important;
    border: 1px solid var(--line-strong) !important;
    border-radius: 10px !important;
}

div[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background: var(--surface-soft) !important;
    border-color: var(--line) !important;
    border-radius: 10px !important;
    color: var(--ink) !important;
}

div[data-testid="stSelectbox"] [data-baseweb="select"] span,
div[data-testid="stSelectbox"] [data-baseweb="select"] input {
    color: var(--ink) !important;
}

[data-testid="stWidgetLabel"] p {
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    color: var(--ink-2) !important;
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
    font-family: var(--font-ar) !important;
}

[role="option"]:hover,
[aria-selected="true"][role="option"] {
    background: var(--primary-soft) !important;
    color: var(--primary) !important;
}

/* ---------------- Buttons ---------------- */
.stButton button,
.stDownloadButton button,
[data-testid="stPopover"] button {
    border-radius: 10px !important;
    border: 1px solid var(--line) !important;
    background: var(--surface) !important;
    color: var(--ink-2) !important;
    min-height: 40px !important;
    font-weight: 500 !important;
    transition: all 0.15s ease !important;
}

.stButton button p,
.stDownloadButton button p,
[data-testid="stPopover"] button p {
    font-size: 0.84rem !important;
}

.stButton button:hover,
.stDownloadButton button:hover,
[data-testid="stPopover"] button:hover {
    border-color: var(--primary-border) !important;
    background: var(--primary-soft) !important;
    color: var(--primary) !important;
}

.stButton button[kind="primary"] {
    background: linear-gradient(180deg, #2563eb 0%, #1d4ed8 100%) !important;
    border-color: #1d4ed8 !important;
    color: #ffffff !important;
    min-height: 46px !important;
    box-shadow: 0 8px 18px -8px rgba(29, 78, 216, 0.55) !important;
}

.stButton button[kind="primary"] p {
    font-size: 0.94rem !important;
    font-weight: 600 !important;
    color: #ffffff !important;
}

.stButton button[kind="primary"]:hover {
    background: linear-gradient(180deg, #1d4ed8 0%, #1e40af 100%) !important;
    border-color: #1e40af !important;
    color: #ffffff !important;
    transform: translateY(-1px);
}

[class*="st-key-ex_"] button {
    border-radius: 999px !important;
    min-height: 36px !important;
    padding: 0.25rem 0.65rem !important;
    background: var(--surface-soft) !important;
    border-color: var(--line) !important;
}

[class*="st-key-ex_"] button p {
    font-size: 0.78rem !important;
    color: var(--ink-2) !important;
}

[class*="st-key-ex_"] button:hover {
    background: var(--primary-soft) !important;
    border-color: var(--primary-border) !important;
}

[class*="st-key-hist_"] button {
    justify-content: flex-start !important;
    text-align: right !important;
    min-height: 38px !important;
    padding: 0.35rem 0.7rem !important;
    background: var(--surface-soft) !important;
    border-color: var(--line) !important;
}

[class*="st-key-hist_"] button p {
    font-size: 0.8rem !important;
    text-align: right !important;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

/* Toggle switch */
[data-testid="stCheckbox"] label > span + div {
    direction: ltr;
}
[data-testid="stCheckbox"] label[data-selected="true"] > span + div {
    background: var(--primary) !important;
}
[data-testid="stCheckbox"] label:not([data-selected="true"]) > span + div {
    background: #cbd5e1 !important;
}

/* Popover body */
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
    font-family: var(--font-ar) !important;
    white-space: pre-wrap !important;
    padding-inline-end: 2.2rem !important;
    font-size: 0.88rem !important;
    line-height: 1.8 !important;
    background: var(--surface-soft) !important;
    color: var(--ink) !important;
}

/* ---------------- Empty State Bento ---------------- */
.mj-empty {
    background: var(--surface);
    border: 1px dashed var(--line-strong);
    border-radius: var(--radius-md);
    padding: 1.45rem 1.3rem;
    margin-top: 0.6rem;
}

.mj-empty-head {
    font-size: 1rem;
    font-weight: 700;
    color: var(--ink);
    margin-bottom: 0.2rem;
}

.mj-empty-sub {
    font-size: 0.84rem;
    color: var(--muted);
    margin-bottom: 1rem;
}

.mj-feature-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.7rem;
}

.mj-feature {
    background: var(--surface-soft);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 0.85rem 0.9rem;
}

.mj-feature em {
    font-style: normal;
    display: inline-grid;
    place-items: center;
    width: 28px;
    height: 28px;
    border-radius: 8px;
    background: var(--primary-soft);
    border: 1px solid var(--primary-border);
    color: var(--primary);
    font-family: var(--font-mono);
    font-size: 0.72rem;
    font-weight: 600;
    margin-bottom: 0.5rem;
}

.mj-feature strong {
    display: block;
    font-size: 0.85rem;
    color: var(--ink);
    margin-bottom: 0.15rem;
}

.mj-feature span {
    display: block;
    font-size: 0.76rem;
    color: var(--muted);
    line-height: 1.55;
}

/* ---------------- Answer Spotlight Card ---------------- */
.mj-answer {
    background: var(--surface);
    border: 1px solid var(--line-strong);
    border-top: 4px solid var(--primary);
    border-radius: var(--radius-md);
    box-shadow: var(--shadow-md);
    overflow: hidden;
    margin-top: 0.75rem;
    animation: mjRise 0.28s cubic-bezier(0.22, 1, 0.36, 1);
}

@keyframes mjRise {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}

@media (prefers-reduced-motion: reduce) {
    .mj-answer, .mj-status i { animation: none; }
}

.mj-ans-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.6rem;
    padding: 0.82rem 1.25rem;
    background: var(--surface-soft);
    border-bottom: 1px solid var(--line);
}

.mj-ans-tags {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.45rem;
}

.mj-rank-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    padding: 0.18rem 0.58rem;
    border-radius: 7px;
    background: var(--ink);
    color: #ffffff;
    font-size: 0.74rem;
    font-weight: 600;
}

.mj-intent-pill {
    display: inline-flex;
    align-items: center;
    padding: 0.18rem 0.7rem;
    border-radius: 999px;
    background: var(--primary-soft);
    border: 1px solid var(--primary-border);
    color: var(--primary);
    font-size: 0.77rem;
    font-weight: 600;
}

.mj-match-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    padding: 0.18rem 0.65rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
}

.mj-match-pill.yes {
    background: var(--ok-soft);
    border: 1px solid var(--ok-border);
    color: var(--ok);
}

.mj-match-pill.no {
    background: var(--surface-mute);
    border: 1px solid var(--line-strong);
    color: var(--ink-2);
}

.mj-shift-pill {
    display: inline-flex;
    align-items: center;
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    background: #fefce8;
    border: 1px solid #fde047;
    color: #854d0e;
}

.mj-latency {
    font-size: 0.76rem;
    color: var(--muted);
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
}

.mj-latency b {
    font-family: var(--font-mono);
    color: var(--ink);
    direction: ltr;
    unicode-bidi: isolate;
}

.mj-matched-q {
    margin: 1rem 1.25rem 0;
    padding: 0.68rem 0.95rem;
    border-radius: 10px;
    background: var(--surface-soft);
    border: 1px solid var(--line);
    border-right: 3px solid var(--primary-border);
    font-size: 0.85rem;
    color: var(--ink-2);
    line-height: 1.65;
}

.mj-matched-q small {
    display: block;
    font-size: 0.71rem;
    color: var(--muted);
    margin-bottom: 0.15rem;
}

.mj-ans-body {
    padding: 1.15rem 1.25rem 1.25rem;
    font-size: 1.12rem;
    line-height: 2.02;
    color: var(--ink);
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

.mj-src-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1px;
    background: var(--line);
    border-top: 1px solid var(--line);
}

.mj-src-cell {
    background: var(--surface-soft);
    padding: 0.72rem 1.1rem;
}

.mj-src-cell small {
    display: block;
    font-size: 0.71rem;
    color: var(--muted);
    margin-bottom: 0.15rem;
}

.mj-src-cell b {
    font-size: 0.89rem;
    font-weight: 600;
    color: var(--ink);
}

.mj-inline-warn {
    padding: 0.62rem 1.15rem;
    background: var(--warn-soft);
    border-top: 1px solid var(--warn-border);
    color: var(--warn);
    font-size: 0.8rem;
    line-height: 1.6;
}

/* ---------------- Section Titles & Expanders ---------------- */
.mj-section {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin: 1.25rem 0 0.55rem;
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--ink);
}

.mj-count-pill {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    padding: 0.12rem 0.52rem;
    border-radius: 999px;
    background: var(--surface-mute);
    color: var(--ink-2);
    border: 1px solid var(--line);
    direction: ltr;
}

div[data-testid="stExpander"] details {
    background: var(--surface) !important;
    border: 1px solid var(--line) !important;
    border-radius: 12px !important;
    box-shadow: var(--shadow-sm);
    margin-bottom: 0.45rem;
    overflow: hidden;
}

div[data-testid="stExpander"] summary {
    direction: rtl !important;
    text-align: right !important;
    background: var(--surface) !important;
    color: var(--ink) !important;
    padding: 0.78rem 1rem !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
}

div[data-testid="stExpander"] summary:hover {
    background: var(--surface-soft) !important;
    color: var(--primary) !important;
}

.mj-rel-body {
    padding: 0.25rem 0.1rem 0.2rem;
}

.mj-rel-q {
    font-size: 0.84rem;
    color: var(--ink-2);
    background: var(--surface-soft);
    border-right: 3px solid var(--line-strong);
    border-radius: 8px;
    padding: 0.55rem 0.8rem;
    margin-bottom: 0.65rem;
    line-height: 1.7;
}

.mj-rel-a {
    font-size: 0.96rem;
    line-height: 1.95;
    color: var(--ink);
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    margin-bottom: 0.7rem;
}

.mj-rel-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    align-items: center;
}

.mj-chip {
    display: inline-flex;
    align-items: center;
    padding: 0.14rem 0.55rem;
    border-radius: 999px;
    font-size: 0.73rem;
    background: var(--surface-mute);
    color: var(--ink-2);
    border: 1px solid var(--line);
}

.mj-chip.ok {
    background: var(--ok-soft);
    color: var(--ok);
    border-color: var(--ok-border);
}

.mj-chip.blue {
    background: var(--primary-soft);
    color: var(--primary);
    border-color: var(--primary-border);
}

/* ---------------- KPI Grids & Developer Inspector ---------------- */
.mj-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
    gap: 0.6rem;
    margin: 0.5rem 0 0.75rem;
}

.mj-kpi {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    box-shadow: var(--shadow-sm);
}

.mj-kpi small {
    display: block;
    font-size: 0.73rem;
    color: var(--muted);
    margin-bottom: 0.25rem;
}

.mj-kpi b {
    font-size: 1.32rem;
    font-weight: 700;
    color: var(--ink);
    font-family: var(--font-mono);
    direction: ltr;
    unicode-bidi: isolate;
}

.mj-dev-box {
    background: var(--surface);
    border: 1px solid var(--line-strong);
    border-radius: 14px;
    padding: 1rem 1.1rem;
    margin-top: 0.55rem;
}

.mj-dev-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    padding-bottom: 0.65rem;
    border-bottom: 1px solid var(--line);
    margin-bottom: 0.75rem;
    font-size: 0.82rem;
    color: var(--muted);
}

.mj-dev-head b {
    color: var(--ink);
}

.mj-score-list {
    display: grid;
    gap: 0.45rem;
    margin: 0.8rem 0;
}

.mj-score-row {
    display: grid;
    grid-template-columns: 44px 1fr 78px;
    gap: 0.65rem;
    align-items: center;
    font-size: 0.78rem;
}

.mj-track {
    display: flex;
    height: 10px;
    background: var(--surface-mute);
    border-radius: 999px;
    overflow: hidden;
}

.mj-seg-e5 {
    display: block;
    height: 100%;
    background: #64748b;
}

.mj-seg-e5.top {
    background: var(--primary);
}

.mj-seg-bonus {
    display: block;
    height: 100%;
    background: var(--ok);
}

.mj-legend {
    display: flex;
    gap: 1rem;
    flex-wrap: wrap;
    font-size: 0.73rem;
    color: var(--muted);
    margin-bottom: 0.5rem;
}

.mj-legend i {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 3px;
    margin-left: 0.35rem;
    vertical-align: middle;
}

.mj-table-wrap {
    overflow-x: auto;
    border: 1px solid var(--line);
    border-radius: 10px;
    direction: ltr;
}

.mj-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.79rem;
    direction: ltr;
    margin: 0;
}

.mj-table th,
.mj-table td {
    padding: 0.52rem 0.68rem;
    border-bottom: 1px solid var(--line);
    text-align: left;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
}

.mj-table th {
    background: var(--surface-soft);
    color: var(--muted);
    font-weight: 600;
}

.mj-table tr:last-child td {
    border-bottom: 0;
}

.mj-delta-up { color: var(--ok); font-weight: 700; }
.mj-delta-dn { color: var(--bad); font-weight: 700; }
.mj-delta-eq { color: var(--muted); }

/* ---------------- Sidebar Scope & History ---------------- */
.mj-scope-badge {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.52rem 0.75rem;
    border-radius: 10px;
    background: var(--surface-soft);
    border: 1px solid var(--line);
    font-size: 0.77rem;
    color: var(--ink-2);
    margin-top: 0.4rem;
}

.mj-scope-badge.active {
    background: var(--primary-soft);
    border-color: var(--primary-border);
    color: var(--primary);
}

.mj-scope-badge b {
    font-family: var(--font-mono);
    direction: ltr;
}

.mj-hist-meta {
    font-size: 0.71rem;
    color: var(--muted);
    margin: -0.25rem 0 0.5rem;
    padding-inline: 0.25rem;
    display: flex;
    justify-content: space-between;
    gap: 0.4rem;
}

.mj-hist-empty {
    font-size: 0.8rem;
    color: var(--muted);
    background: var(--surface-soft);
    border: 1px dashed var(--line-strong);
    border-radius: 10px;
    padding: 0.85rem;
    text-align: center;
    line-height: 1.6;
}

/* ---------------- Explorer Bars ---------------- */
.mj-bar-card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius-md);
    padding: 1rem 1.15rem;
    box-shadow: var(--shadow-sm);
    height: 100%;
}

.mj-bar-card h4 {
    margin: 0 0 0.75rem;
    font-size: 0.9rem;
    font-weight: 700;
    color: var(--ink);
}

.mj-bar {
    display: grid;
    grid-template-columns: minmax(95px, 165px) 1fr 66px;
    gap: 0.65rem;
    align-items: center;
    font-size: 0.8rem;
    margin: 0.45rem 0;
    color: var(--ink-2);
}

.mj-bar-track {
    height: 9px;
    background: var(--surface-mute);
    border-radius: 999px;
    overflow: hidden;
}

.mj-bar-fill {
    display: block;
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #94a3b8 0%, #64748b 100%);
}

.mj-bar-fill.primary {
    background: linear-gradient(90deg, #3b82f6 0%, #1d4ed8 100%);
}

.mj-bar-fill.ok {
    background: linear-gradient(90deg, #10b981 0%, #059669 100%);
}

.mj-bar b {
    font-family: var(--font-mono);
    font-size: 0.76rem;
    text-align: left;
    direction: ltr;
    color: var(--ink);
}

/* ---------------- Pipeline & Architecture ---------------- */
.mj-pipeline {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.65rem;
    margin: 0.5rem 0 1.2rem;
}

.mj-pipe-step {
    background: var(--surface);
    border: 1px solid var(--line);
    border-top: 3px solid var(--primary);
    border-radius: 12px;
    padding: 0.95rem 1rem;
    box-shadow: var(--shadow-sm);
}

.mj-pipe-num {
    display: inline-grid;
    place-items: center;
    width: 26px;
    height: 26px;
    border-radius: 8px;
    background: var(--primary-soft);
    color: var(--primary);
    font-family: var(--font-mono);
    font-size: 0.76rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
}

.mj-pipe-step strong {
    display: block;
    font-size: 0.89rem;
    color: var(--ink);
    margin-bottom: 0.25rem;
}

.mj-pipe-step small {
    display: block;
    font-family: var(--font-mono);
    font-size: 0.72rem;
    color: var(--muted);
    direction: ltr;
    text-align: right;
    line-height: 1.5;
}

.mj-intent-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 0.6rem;
    margin-top: 0.5rem;
}

.mj-intent-card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 11px;
    padding: 0.75rem 0.9rem;
    display: flex;
    align-items: center;
    gap: 0.65rem;
}

.mj-intent-code {
    font-family: var(--font-mono);
    font-size: 0.68rem;
    font-weight: 700;
    color: var(--primary);
    background: var(--primary-soft);
    border: 1px solid var(--primary-border);
    border-radius: 7px;
    padding: 0.25rem 0.45rem;
    flex: none;
}

.mj-intent-card div {
    font-size: 0.83rem;
    font-weight: 600;
    color: var(--ink);
    line-height: 1.45;
}

.mj-panel-note {
    background: var(--surface);
    border: 1px solid var(--line);
    border-right: 4px solid var(--warn);
    border-radius: 12px;
    padding: 0.95rem 1.15rem;
    font-size: 0.84rem;
    color: var(--ink-2);
    line-height: 1.85;
}

.mj-panel-note ul {
    margin: 0.3rem 0 0;
    padding-inline-start: 1.25rem;
}

.mj-chip-cloud {
    display: flex;
    flex-wrap: wrap;
    gap: 0.42rem;
    margin-top: 0.45rem;
}

/* Alerts */
[data-testid="stAlertContainer"] {
    border-radius: 11px !important;
}

/* Footer */
.mj-foot {
    margin-top: 2.2rem;
    padding-top: 1rem;
    border-top: 1px solid var(--line);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.6rem;
    font-size: 0.78rem;
    color: var(--muted);
}

.mj-foot a {
    color: var(--primary);
    text-decoration: none;
    font-weight: 600;
}

.mj-foot a:hover {
    text-decoration: underline;
}

/* Responsive */
@media (max-width: 900px) {
    .block-container { padding: 1rem 0.9rem 2.2rem !important; }
    .mj-hero-left { align-items: flex-start; }
    .mj-feature-grid { grid-template-columns: 1fr; }
    .mj-src-grid { grid-template-columns: 1fr; }
    .mj-pipeline { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .mj-bar { grid-template-columns: minmax(85px, 120px) 1fr 58px; }
}

@media (max-width: 560px) {
    .mj-pipeline { grid-template-columns: 1fr; }
    .mj-ans-body { font-size: 1.02rem; }
}
</style>
"""


# =====================================================================
# HTML UI Components
# =====================================================================


def render_hero(slot, state: str, label: str, stats: list | None = None) -> None:
    tel_html = ""
    if stats:
        chips = "".join(
            f'<span class="mj-tel-chip"><b>{escape(v)}</b>{escape(k)}</span>'
            for k, v in stats[:3]
        )
        tel_html = f'<div class="mj-telemetry">{chips}</div>'

    slot.html(
        '<div class="mj-hero">'
        '  <div class="mj-hero-inner">'
        '    <div class="mj-hero-right">'
        f'      <div class="mj-mark">{escape(BRAND.replace("ُ", "")[:1])}</div>'
        '      <div>'
        '        <div class="mj-brand-row">'
        f'          <span class="mj-brand-name">{escape(BRAND)}</span>'
        '          <span class="mj-version-pill">Arabic FAQ · RAG</span>'
        '        </div>'
        f'        <p class="mj-tagline">{escape(TAGLINE)} — إجابات موثّقة من قاعدة المعرفة مع تصنيف تلقائي للنية وفلترة ذكية للنطاق.</p>'
        '      </div>'
        '    </div>'
        '    <div class="mj-hero-left">'
        '      <div class="mj-status-row">'
        f'        <span class="mj-status {state}" role="status"><i></i>{escape(label)}</span>'
        f'        <a class="mj-gh-link" href="{GITHUB_URL}" target="_blank" rel="noopener">GitHub ↗</a>'
        '      </div>'
        f'      {tel_html}'
        '    </div>'
        '  </div>'
        '</div>'
    )


def render_kpi_grid(items: list) -> None:
    cells = "".join(
        f'<div class="mj-kpi"><small>{escape(k)}</small><b>{escape(str(v))}</b></div>'
        for k, v in items
    )
    st.html(f'<div class="mj-kpi-grid">{cells}</div>')


def render_empty_state() -> None:
    st.html(
        '<div class="mj-empty">'
        '  <div class="mj-empty-head">ابدأ بطرح سؤالك بالعربية</div>'
        '  <div class="mj-empty-sub">اختر أحد الأمثلة أعلاه أو اكتب استفسارك مباشرة، ويمكنك تضييق البحث لدولة أو شركة محددة من اللوحة الجانبية.</div>'
        '  <div class="mj-feature-grid">'
        '    <div class="mj-feature"><em>01</em><strong>تصنيف ذكي للنية</strong><span>تمييز نوع الطلب تلقائياً قبل إعادة ترتيب المرشحين لتحسين دقة التطابق.</span></div>'
        '    <div class="mj-feature"><em>02</em><strong>بحث دلالي فائق السرعة</strong><span>فهرس FAISS فوق تمثيلات E5 متعددة اللغات مع إمكانية الفلترة حسب النطاق.</span></div>'
        '    <div class="mj-feature"><em>03</em><strong>إجابة حرفية موثّقة</strong><span>نقل مباشر من قاعدة المعرفة دون توليد نص عشوائي، مع عرض السؤال والشركة المصدر.</span></div>'
        '  </div>'
        '</div>'
    )


def render_answer_card(best: dict, intent: str, elapsed_ms: float, multi_company: bool, filtered_active: bool) -> None:
    matched_intent = bool(best.get("intent_match", False))
    match_cls = "yes" if matched_intent else "no"
    match_text = "✓ متطابقة مع النية" if matched_intent else "○ تطابق دلالي"

    shift = int(best["rank"]) - int(best["rerank_rank"])
    shift_html = ""
    if shift > 0:
        shift_html = f'<span class="mj-shift-pill">↑ صعدت من #{int(best["rank"])}</span>'

    scope_tag = '<span class="mj-chip blue">نطاق مفلتر</span>' if filtered_active else ""

    source_cells = "".join(
        f'<div class="mj-src-cell"><small>{label}</small><b>{ar(best[key])}</b></div>'
        for label, key in (("الشركة المصدر", "company"), ("المجال", "domain"), ("الدولة", "country"))
    )

    warn_html = ""
    if multi_company:
        warn_html = (
            '<div class="mj-inline-warn">'
            'ملاحظة: توجد نتائج من أكثر من شركة ضمن الإجابات المسترجعة، وقد تختلف الرسوم والإجراءات بينها — استخدم <b>تصفية النطاق</b> لتخصيص البحث لشركة أو دولة واحدة.'
            '</div>'
        )

    st.html(
        '<div class="mj-answer">'
        '  <div class="mj-ans-head">'
        '    <div class="mj-ans-tags">'
        '      <span class="mj-rank-pill">#1 أفضل مطابقة</span>'
        f'      <span class="mj-intent-pill">{ar(intent)}</span>'
        f'      <span class="mj-match-pill {match_cls}">{match_text}</span>'
        f'      {shift_html}{scope_tag}'
        '    </div>'
        f'    <span class="mj-latency">زمن الاسترجاع <b>{elapsed_ms:.0f} ms</b></span>'
        '  </div>'
        '  <div class="mj-matched-q">'
        '    <small>السؤال الأقرب في قاعدة المعرفة</small>'
        f'    {escape(str(best["question"]))}'
        '  </div>'
        f'  <div class="mj-ans-body">{escape(str(best["answer"]))}</div>'
        f'  <div class="mj-src-grid">{source_cells}</div>'
        f'  {warn_html}'
        '</div>'
    )


def render_dev_inspector(
    results: list,
    intent: str,
    meta_info: dict,
) -> None:
    best = results[0]
    bonus_best = float(best["final_score"]) - float(best["e5_score"])
    shift_best = int(best["rank"]) - int(best["rerank_rank"])
    shift_str = f"+{shift_best}" if shift_best > 0 else str(shift_best)

    mode_label = (
        f'Filtered Pool ({meta_info["matched_candidates"]}/{meta_info["pool_k"]})'
        if meta_info["filtered_active"]
        else f'Global FAISS (Top {meta_info["pool_k"]})'
    )

    kpis = (
        ("E5 Similarity", f'{float(best["e5_score"]):.4f}'),
        ("Intent Bonus", f'+{bonus_best:.3f}'),
        ("Final Score", f'{float(best["final_score"]):.4f}'),
        ("Rank Shift", shift_str),
        ("Alpha (α)", f'{meta_info["alpha"]:.3f}'),
    )
    kpi_html = "".join(
        f'<div class="mj-kpi"><small>{escape(k)}</small><b>{escape(v)}</b></div>'
        for k, v in kpis
    )

    score_rows = []
    for r in results:
        e5 = float(r["e5_score"])
        final = float(r["final_score"])
        bonus = max(0.0, final - e5)
        e5_w = clamp01(e5) * 100.0
        bonus_w = min(clamp01(bonus) * 100.0, max(0.0, 100.0 - e5_w))
        top_cls = "top" if int(r["rerank_rank"]) == 1 else ""
        score_rows.append(
            f'<div class="mj-score-row">'
            f'<span class="mono">#{int(r["rerank_rank"])}</span>'
            f'<div class="mj-track"><i class="mj-seg-e5 {top_cls}" style="width:{e5_w:.2f}%"></i>'
            f'<i class="mj-seg-bonus" style="width:{bonus_w:.2f}%"></i></div>'
            f'<b class="mono">{final:.4f}</b>'
            '</div>'
        )

    table_rows = []
    for r in results:
        e5 = float(r["e5_score"])
        final = float(r["final_score"])
        bonus = final - e5
        delta = int(r["rank"]) - int(r["rerank_rank"])
        if delta > 0:
            delta_html = f'<span class="mj-delta-up">↑ +{delta}</span>'
        elif delta < 0:
            delta_html = f'<span class="mj-delta-dn">↓ {delta}</span>'
        else:
            delta_html = '<span class="mj-delta-eq">—</span>'
        match_html = "✓" if r.get("intent_match") else "—"
        table_rows.append(
            '<tr>'
            f'<td><strong>#{int(r["rerank_rank"])}</strong></td>'
            f'<td>#{int(r["rank"])}</td>'
            f'<td>{delta_html}</td>'
            f'<td>{e5:.4f}</td>'
            f'<td>+{bonus:.3f}</td>'
            f'<td><strong>{final:.4f}</strong></td>'
            f'<td>{match_html}</td>'
            f'<td dir="auto">{ar(r["company"])}</td>'
            f'<td dir="auto">{ar(r["country"])}</td>'
            f'<td>{escape(str(r["id"]))}</td>'
            f'<td>{escape(str(r["chunk_idx"]))}</td>'
            '</tr>'
        )

    st.html(
        '<div class="mj-dev-box">'
        '  <div class="mj-dev-head">'
        f'    <span><b>Predicted Intent:</b> <span class="mono">{escape(intent)}</span></span>'
        f'    <span class="mono">{escape(mode_label)}</span>'
        '  </div>'
        f'  <div class="mj-kpi-grid">{kpi_html}</div>'
        '  <div class="mj-legend">'
        '    <span><i style="background:#1d4ed8"></i>تشابه E5 (الأفضل)</span>'
        '    <span><i style="background:#64748b"></i>تشابه E5</span>'
        '    <span><i style="background:#059669"></i>مكافأة تطابق النية</span>'
        '  </div>'
        f'  <div class="mj-score-list">{"".join(score_rows)}</div>'
        '  <div class="mj-table-wrap">'
        '    <table class="mj-table">'
        '      <thead><tr>'
        '        <th>Final</th><th>FAISS</th><th>Δ</th><th>E5</th><th>Bonus</th>'
        '        <th>Score</th><th>Match</th><th>Company</th><th>Country</th><th>ID</th><th>Chunk</th>'
        '      </tr></thead>'
        f'      <tbody>{"".join(table_rows)}</tbody>'
        '    </table>'
        '  </div>'
        '</div>'
    )


def render_related_body(item: dict, dev_mode: bool) -> None:
    match_chip = (
        '<span class="mj-chip ok">✓ متطابقة مع النية</span>'
        if item.get("intent_match")
        else '<span class="mj-chip">تشابه دلالي</span>'
    )
    dev_chips = ""
    if dev_mode:
        bonus = float(item["final_score"]) - float(item["e5_score"])
        dev_chips = (
            f'<span class="mj-chip blue mono">FAISS #{int(item["rank"])} → #{int(item["rerank_rank"])}</span>'
            f'<span class="mj-chip mono">E5 {float(item["e5_score"]):.4f}</span>'
            f'<span class="mj-chip mono">+{bonus:.3f}</span>'
            f'<span class="mj-chip mono">final {float(item["final_score"]):.4f}</span>'
            f'<span class="mj-chip mono">ID {escape(str(item["id"]))} · c{escape(str(item["chunk_idx"]))}</span>'
        )

    st.html(
        '<div class="mj-rel-body">'
        f'  <div class="mj-rel-q">{escape(str(item["question"]))}</div>'
        f'  <div class="mj-rel-a">{escape(str(item["answer"]))}</div>'
        '  <div class="mj-rel-meta">'
        f'    <span class="mj-chip">{ar(item["company"])}</span>'
        f'    <span class="mj-chip">{ar(item["domain"])}</span>'
        f'    <span class="mj-chip">{ar(item["country"])}</span>'
        f'    {match_chip}{dev_chips}'
        '  </div>'
        '</div>'
    )


def render_distribution_card(title: str, series: pd.Series, bar_cls: str = "primary", limit: int = 10) -> None:
    if series.empty:
        st.html(f'<div class="mj-bar-card"><h4>{escape(title)}</h4><p class="mj-card-sub">لا توجد بيانات متاحة.</p></div>')
        return
    top = series.head(limit)
    total = int(series.sum()) or 1
    max_val = int(top.max()) or 1
    rows = []
    for name, count in top.items():
        pct = (int(count) / max_val) * 100.0
        share = (int(count) / total) * 100.0
        rows.append(
            '<div class="mj-bar">'
            f'<span>{ar(name)}</span>'
            f'<div class="mj-bar-track"><i class="mj-bar-fill {bar_cls}" style="width:{pct:.1f}%"></i></div>'
            f'<b>{int(count):,} · {share:.0f}%</b>'
            '</div>'
        )
    st.html(f'<div class="mj-bar-card"><h4>{escape(title)}</h4>{"".join(rows)}</div>')


def render_architecture_tab(
    metadata: pd.DataFrame,
    kb_stats: list,
    model_name: str,
    top_k: int,
    final_k: int,
    alpha: float,
) -> None:
    st.html('<div class="mj-section"><span>قاعدة المعرفة المحمّلة حالياً</span></div>')
    render_kpi_grid(kb_stats)

    steps = (
        ("01", "تصنيف نية السؤال", "TF-IDF (char 3–5) + LinearSVC"),
        ("02", "تمثيل دلالي للسؤال", model_name),
        ("03", "استرجاع المرشحين", f"FAISS IndexFlatIP · Top {top_k}"),
        ("04", "إعادة الترتيب بالنية", f"final = E5 + {alpha} × match · Top {final_k}"),
    )
    pipe_html = "".join(
        f'<div class="mj-pipe-step"><span class="mj-pipe-num">{num}</span>'
        f'<strong>{escape(title)}</strong><small>{escape(detail)}</small></div>'
        for num, title, detail in steps
    )
    st.html(
        '<div class="mj-section"><span>معمارية النظام (Pipeline)</span></div>'
        f'<div class="mj-pipeline">{pipe_html}</div>'
    )

    st.html(
        '<div class="mj-section"><span>نتائج التقييم خارج الخدمة</span>'
        '<span class="mj-count-pill">500 Queries · Reference</span></div>'
    )
    render_kpi_grid(list(CLASSIFIER_METRICS))

    align_rows = "".join(
        '<div class="mj-bar" style="grid-template-columns:minmax(160px,245px) 1fr 56px">'
        f'<span>{escape(name)}</span>'
        f'<div class="mj-bar-track"><i class="mj-bar-fill {"ok" if is_main else ""}" style="width:{val}%"></i></div>'
        f'<b>{val:.1f}%</b>'
        '</div>'
        for name, val, is_main in INTENT_ALIGNMENT
    )
    st.html(
        '<div class="mj-bar-card">'
        '  <h4>تطابق النية في أول 3 نتائج غير مكررة</h4>'
        f'  {align_rows}'
        '  <p class="mj-card-sub" style="margin:0.7rem 0 0">أرقام مرجعية ثابتة من دفتر التقييم في المستودع (<span class="mono">notebooks/Arabic_FAQ_RAG.ipynb</span>) وليست قياسات حية. تقيس تطابق نوع الطلب فقط.</p>'
        '</div>'
    )

    st.html('<div class="mj-section"><span>أنواع الطلبات المدعومة (8 نوايا)</span></div>')
    intent_cards = "".join(
        f'<div class="mj-intent-card"><span class="mj-intent-code">{escape(INTENT_CODES.get(k, "INT"))}</span>'
        f'<div>{escape(label)}</div></div>'
        for k, label in INTENTS.items()
    )
    st.html(f'<div class="mj-intent-grid">{intent_cards}</div>')

    countries = sorted(metadata["country"].dropna().astype(str).unique().tolist())
    domains = sorted(metadata["domain"].dropna().astype(str).unique().tolist())
    c_chips = "".join(f'<span class="mj-chip">{ar(c)}</span>' for c in countries)
    d_chips = "".join(f'<span class="mj-chip blue">{ar(d)}</span>' for d in domains)
    st.html(
        '<div class="mj-section"><span>تغطية الدول والمجالات</span></div>'
        f'<div class="mj-bar-card"><h4>الدول ({len(countries)})</h4><div class="mj-chip-cloud">{c_chips}</div>'
        f'<h4 style="margin-top:1rem">المجالات ({len(domains)})</h4><div class="mj-chip-cloud">{d_chips}</div></div>'
    )

    st.html(
        '<div class="mj-section"><span>حدود النظام الحالية</span></div>'
        '<div class="mj-panel-note">'
        '  <ul>'
        '    <li><b>إجابات استخراجية فقط:</b> النظام ينقل أقرب إجابة موثقة من قاعدة المعرفة كما هي دون توليد نص جديد لتجنب الهلوسة.</li>'
        '    <li><b>لا يوجد حد أدنى للتشابه:</b> قد يعرض أقرب نتيجة حتى لو كان السؤال خارج نطاق قاعدة المعرفة.</li>'
        '    <li><b>استرجاع مستقل لكل سؤال:</b> لا يحتفظ النظام بسياق محادثة متعدد الجولات بين الأسئلة المتتالية.</li>'
        '    <li><b>نطاق الفلترة:</b> عند تفعيل فلاتر الدولة/المجال/الشركة يتم البحث ضمن أوسع '
        f'    <span class="mono">{FILTER_POOL_K}</span> مرشح دلالي من FAISS قبل إعادة الترتيب.</li>'
        '  </ul>'
        '</div>'
    )


def render_footer() -> None:
    st.html(
        f'<div class="mj-foot">'
        f'<span>{escape(BRAND)} · استرجاع دلالي موثّق للأسئلة الشائعة بالعربية</span>'
        f'<a href="{GITHUB_URL}" target="_blank" rel="noopener">عرض المشروع على GitHub ↗</a>'
        '</div>'
    )


# =====================================================================
# Model Loading, Filtering & Search Layer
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
    items = [
        ("مقطع مفهرس", f"{len(_metadata):,}"),
        ("شركة", f"{_metadata['company'].nunique():,}"),
        ("مجال", f"{_metadata['domain'].nunique():,}"),
        ("دولة", f"{_metadata['country'].nunique():,}"),
    ]
    if "id" in _metadata.columns:
        items.append(("سؤال فريد", f"{_metadata['id'].nunique():,}"))
    return items


def subset_metadata(metadata: pd.DataFrame, country: str, domain: str, company: str = ALL_OPTION) -> pd.DataFrame:
    df = metadata
    if country != ALL_OPTION:
        df = df[df["country"].astype(str) == country]
    if domain != ALL_OPTION:
        df = df[df["domain"].astype(str) == domain]
    if company != ALL_OPTION:
        df = df[df["company"].astype(str) == company]
    return df


def _matches_filters(item: dict, country: str, domain: str, company: str) -> bool:
    if country != ALL_OPTION and str(item.get("country", "")) != country:
        return False
    if domain != ALL_OPTION and str(item.get("domain", "")) != domain:
        return False
    if company != ALL_OPTION and str(item.get("company", "")) != company:
        return False
    return True


def run_search(
    question: str,
    country: str,
    domain: str,
    company: str,
    retrieval_k: int,
    final_k: int,
    alpha: float,
):
    intent = classifier.predict(question)
    filtered_active = any(v != ALL_OPTION for v in (country, domain, company))
    effective_k = max(retrieval_k, final_k)
    pool_k = min(len(retriever.metadata), max(effective_k, FILTER_POOL_K)) if filtered_active else effective_k

    candidates = retriever.search(question, top_k=pool_k)
    if filtered_active:
        candidates = [c for c in candidates if _matches_filters(c, country, domain, company)]

    active_reranker = reranker if abs(alpha - RERANK_ALPHA) < 1e-9 else IntentAwareReranker(alpha=alpha)
    if not candidates:
        results = []
    else:
        results = active_reranker.rerank(
            candidates,
            predicted_intent=intent,
            top_k=min(final_k, len(candidates)),
        )

    meta_info = {
        "filtered_active": filtered_active,
        "pool_k": pool_k,
        "matched_candidates": len(candidates),
        "retrieval_k": effective_k,
        "final_k": final_k,
        "alpha": alpha,
        "country": country,
        "domain": domain,
        "company": company,
    }
    return intent, results, meta_info


def build_export_payload(record: dict) -> str:
    payload = {
        "brand": BRAND,
        "question": record["question"],
        "predicted_intent": record["intent"],
        "predicted_intent_ar": ar_raw(record["intent"]),
        "latency_ms": round(float(record["elapsed_ms"]), 2),
        "settings": {
            "filtered_active": record["meta"]["filtered_active"],
            "country": None if record["meta"]["country"] == ALL_OPTION else record["meta"]["country"],
            "domain": None if record["meta"]["domain"] == ALL_OPTION else record["meta"]["domain"],
            "company": None if record["meta"]["company"] == ALL_OPTION else record["meta"]["company"],
            "retrieval_top_k": record["meta"]["retrieval_k"],
            "final_top_k": record["meta"]["final_k"],
            "alpha": record["meta"]["alpha"],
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
    defaults = {
        "question": "",
        "flt_country": ALL_OPTION,
        "flt_domain": ALL_OPTION,
        "flt_company": ALL_OPTION,
        "cfg_retrieval_k": RETRIEVAL_TOP_K,
        "cfg_final_k": FINAL_TOP_K,
        "cfg_alpha": RERANK_ALPHA,
        "history": [],
        "dev_mode": False,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def apply_query(text: str) -> None:
    st.session_state.question = text
    st.session_state.run_now = True


def clear_query() -> None:
    st.session_state.question = ""
    st.session_state.pop("search_result", None)


def reset_filters() -> None:
    st.session_state.flt_country = ALL_OPTION
    st.session_state.flt_domain = ALL_OPTION
    st.session_state.flt_company = ALL_OPTION
    if st.session_state.get("question", "").strip():
        st.session_state.run_now = True


def reset_settings() -> None:
    st.session_state.cfg_retrieval_k = RETRIEVAL_TOP_K
    st.session_state.cfg_final_k = FINAL_TOP_K
    st.session_state.cfg_alpha = RERANK_ALPHA
    if st.session_state.get("question", "").strip():
        st.session_state.run_now = True


def rerun_if_active_query() -> None:
    if st.session_state.get("question", "").strip():
        st.session_state.run_now = True


def restore_history(item: dict) -> None:
    st.session_state.question = item["question"]
    st.session_state.flt_country = item["country"]
    st.session_state.flt_domain = item["domain"]
    st.session_state.flt_company = item["company"]
    st.session_state.run_now = True


def clear_history() -> None:
    st.session_state.history = []


def push_history(entry: dict) -> None:
    history = st.session_state.get("history", [])
    key = (entry["question"], entry["country"], entry["domain"], entry["company"])
    filtered = [
        h for h in history
        if (h["question"], h["country"], h["domain"], h["company"]) != key
    ]
    st.session_state.history = ([entry] + filtered)[:MAX_HISTORY]


def show_error(message: str, error: Exception) -> None:
    st.error(message, icon=":material/error:")
    with st.expander("التفاصيل التقنية"):
        st.code(f"{type(error).__name__}: {error}", language=None)


# =====================================================================
# App Bootstrap
# =====================================================================

st.set_page_config(
    page_title=f"{BRAND} | المساعد العربي للأسئلة الشائعة",
    page_icon="💠",
    layout="wide",
)
st.html(CSS)
init_state()

hero_slot = st.empty()
render_hero(hero_slot, "busy", "جاري تجهيز النماذج والفهرس")

try:
    with st.spinner("جاري تحميل مصنّف النوايا وفهرس FAISS ونموذج التضمين... قد يستغرق التشغيل الأول دقيقة إلى دقيقتين."):
        classifier, retriever, reranker = load_system()
except Exception as err:
    render_hero(hero_slot, "down", "النظام غير متاح")
    show_error("تعذّر تحميل النظام. تأكد من الاتصال وأعد تحميل الصفحة.", err)
    st.stop()

metadata = retriever.metadata
kb_stats = knowledge_base_stats(metadata)
render_hero(hero_slot, "ready", "النظام جاهز", kb_stats)

tab_search, tab_explorer, tab_arch = st.tabs([
    ":material/search: مساعد البحث",
    ":material/database: مستكشف البيانات",
    ":material/hub: المعمارية والتقييم",
])

# =====================================================================
# TAB 1: Search Workspace
# =====================================================================

with tab_search:
    # In RTL, the first column renders on the right (primary workspace)
    col_main, col_side = st.columns([2.25, 1], gap="large")

    # -------- Context Rail (Left side in RTL) --------
    with col_side:
        with st.container(border=True, key="filter_panel"):
            st.html(
                '<div class="mj-card-head">'
                '  <span class="mj-card-title"><i></i>تصفية النطاق</span>'
                '  <span class="mj-card-sub">اختياري</span>'
                '</div>'
            )

            country_opts = [ALL_OPTION] + sorted(metadata["country"].dropna().astype(str).unique().tolist())
            if st.session_state.flt_country not in country_opts:
                st.session_state.flt_country = ALL_OPTION
            sel_country = st.selectbox(
                "الدولة",
                options=country_opts,
                format_func=filter_label,
                key="flt_country",
                on_change=rerun_if_active_query,
            )

            df_after_country = subset_metadata(metadata, sel_country, ALL_OPTION)
            domain_opts = [ALL_OPTION] + sorted(df_after_country["domain"].dropna().astype(str).unique().tolist())
            if st.session_state.flt_domain not in domain_opts:
                st.session_state.flt_domain = ALL_OPTION
            sel_domain = st.selectbox(
                "المجال",
                options=domain_opts,
                format_func=filter_label,
                key="flt_domain",
                on_change=rerun_if_active_query,
            )

            df_after_domain = subset_metadata(metadata, sel_country, sel_domain)
            company_opts = [ALL_OPTION] + sorted(df_after_domain["company"].dropna().astype(str).unique().tolist())
            if st.session_state.flt_company not in company_opts:
                st.session_state.flt_company = ALL_OPTION
            sel_company = st.selectbox(
                "الشركة",
                options=company_opts,
                format_func=filter_label,
                key="flt_company",
                on_change=rerun_if_active_query,
            )

            matching_count = len(subset_metadata(metadata, sel_country, sel_domain, sel_company))
            is_filtered = any(v != ALL_OPTION for v in (sel_country, sel_domain, sel_company))
            scope_cls = "active" if is_filtered else ""
            st.html(
                f'<div class="mj-scope-badge {scope_cls}">'
                f'<span>{"المقاطع ضمن الفلتر" if is_filtered else "إجمالي القاعدة"}</span>'
                f'<b>{matching_count:,}</b></div>'
            )

            if is_filtered:
                st.button(
                    "مسح الفلاتر",
                    key="btn_reset_filters",
                    icon=":material/filter_alt_off:",
                    on_click=reset_filters,
                    use_container_width=True,
                )

        with st.container(border=True, key="history_panel"):
            st.html(
                '<div class="mj-card-head">'
                '  <span class="mj-card-title"><i></i>سجل البحث</span>'
                f'  <span class="mj-card-sub">{len(st.session_state.history)}/{MAX_HISTORY}</span>'
                '</div>'
            )
            if not st.session_state.history:
                st.html(
                    '<div class="mj-hist-empty">ستظهر آخر أسئلتك هنا للرجوع إليها ومقارنتها بضغطة واحدة.</div>'
                )
            else:
                for idx, h in enumerate(st.session_state.history):
                    st.button(
                        clean_line(h["question"], 36),
                        key=f"hist_{idx}",
                        on_click=restore_history,
                        args=(h,),
                        use_container_width=True,
                    )
                    scope_short = ar_raw(h["company"]) if h["company"] != ALL_OPTION else (
                        ar_raw(h["country"]) if h["country"] != ALL_OPTION else "الكل"
                    )
                    st.html(
                        f'<div class="mj-hist-meta">'
                        f'<span>{ar(h["intent"])} · {escape(scope_short)}</span>'
                        f'<span class="mono">{h["elapsed_ms"]:.0f} ms</span></div>'
                    )
                st.button(
                    "مسح السجل",
                    key="btn_clear_hist",
                    icon=":material/delete_sweep:",
                    on_click=clear_history,
                    use_container_width=True,
                )

        with st.expander("إعدادات الاسترجاع المتقدمة", icon=":material/tune:"):
            cfg_retrieval_k = st.slider(
                "مرشحو FAISS (Top-K)",
                min_value=5,
                max_value=30,
                step=1,
                key="cfg_retrieval_k",
                on_change=rerun_if_active_query,
            )
            cfg_final_k = st.slider(
                "النتائج المعروضة (Final K)",
                min_value=2,
                max_value=10,
                step=1,
                key="cfg_final_k",
                on_change=rerun_if_active_query,
            )
            cfg_alpha = st.slider(
                "وزن مكافأة النية (α)",
                min_value=0.0,
                max_value=0.15,
                step=0.005,
                format="%.3f",
                key="cfg_alpha",
                on_change=rerun_if_active_query,
            )
            st.button(
                "استعادة الافتراضي",
                key="btn_reset_cfg",
                icon=":material/restart_alt:",
                on_click=reset_settings,
                use_container_width=True,
            )

    # -------- Primary Workspace (Right side in RTL) --------
    with col_main:
        with st.container(border=True, key="composer_card"):
            st.html(
                '<div class="mj-card-head">'
                '  <span class="mj-card-title"><i></i>اسأل قاعدة المعرفة</span>'
                '  <span class="mj-card-sub">Ctrl + Enter للتنفيذ السريع</span>'
                '</div>'
            )
            question = st.text_area(
                "سؤالك",
                key="question",
                height=108,
                label_visibility="collapsed",
                placeholder="مثال: كيف أسترجع المبلغ بعد فشل عملية الدفع بالبطاقة؟",
            )
            btn_search_col, btn_clear_col = st.columns([3.4, 1], gap="small")
            search_clicked = btn_search_col.button(
                "ابحث عن الإجابة",
                type="primary",
                icon=":material/search:",
                use_container_width=True,
            )
            btn_clear_col.button(
                "مسح",
                key="btn_clear_q",
                icon=":material/close:",
                on_click=clear_query,
                use_container_width=True,
            )

            ex_cols = st.columns(len(EXAMPLES), gap="small")
            for i, (col, (tag, ex_text)) in enumerate(zip(ex_cols, EXAMPLES)):
                col.button(
                    f"{tag}: {clean_line(ex_text, 22)}",
                    key=f"ex_{i}",
                    on_click=apply_query,
                    args=(ex_text,),
                    use_container_width=True,
                    help=ex_text,
                )

        # Trigger search
        if search_clicked or st.session_state.pop("run_now", False):
            cleaned_q = question.strip()
            st.session_state.pop("search_result", None)
            if not cleaned_q:
                st.warning("اكتب سؤالك أولاً أو اختر أحد الأمثلة.", icon=":material/edit:")
            else:
                try:
                    with st.spinner("جاري تصنيف النية واسترجاع أقرب الإجابات..."):
                        t0 = perf_counter()
                        intent, results, meta_info = run_search(
                            cleaned_q,
                            sel_country,
                            sel_domain,
                            sel_company,
                            cfg_retrieval_k,
                            cfg_final_k,
                            cfg_alpha,
                        )
                        elapsed_ms = (perf_counter() - t0) * 1000.0
                    record = {
                        "question": cleaned_q,
                        "intent": intent,
                        "results": results,
                        "elapsed_ms": elapsed_ms,
                        "meta": meta_info,
                    }
                    st.session_state.search_result = record
                    push_history({
                        "question": cleaned_q,
                        "intent": intent,
                        "elapsed_ms": elapsed_ms,
                        "country": sel_country,
                        "domain": sel_domain,
                        "company": sel_company,
                    })
                except Exception as err:
                    show_error("تعذّر تنفيذ البحث. حاول مرة أخرى.", err)

        # Render result matching current text
        record = st.session_state.get("search_result")
        if record and record["question"] == question.strip():
            results = record["results"]
            if not results:
                if record["meta"]["filtered_active"]:
                    st.warning(
                        f"لم تظهر نتائج مطابقة للفلاتر الحالية ضمن أفضل {record['meta']['pool_k']} مرشحاً دلالياً. "
                        "جرّب توسيع الفلتر أو مسحه.",
                        icon=":material/filter_alt_off:",
                    )
                else:
                    st.info("لم نجد إجابة مناسبة. جرّب إعادة صياغة السؤال.", icon=":material/search_off:")
            else:
                best = results[0]
                multi_company = len({str(r["company"]) for r in results}) > 1
                render_answer_card(
                    best,
                    record["intent"],
                    record["elapsed_ms"],
                    multi_company=multi_company,
                    filtered_active=record["meta"]["filtered_active"],
                )

                # Action Strip
                st.write("")
                act1, act2, act3 = st.columns([1.05, 1.25, 1.1], gap="small", vertical_alignment="center")
                with act1:
                    with st.popover("نسخ الإجابة", icon=":material/content_copy:", use_container_width=True):
                        st.caption("اضغط أيقونة النسخ أعلى يمين المربع:")
                        st.code(str(best["answer"]), language=None)
                with act2:
                    st.download_button(
                        "تصدير النتيجة JSON",
                        data=build_export_payload(record).encode("utf-8"),
                        file_name="faq_rag_result.json",
                        mime="application/json",
                        icon=":material/download:",
                        use_container_width=True,
                    )
                with act3:
                    dev_mode = st.toggle("وضع المطوّر", key="dev_mode")

                if dev_mode:
                    render_dev_inspector(results, record["intent"], record["meta"])

                # Related Results (excluding #1 so it is never duplicated)
                others = results[1:]
                st.html(
                    '<div class="mj-section">'
                    '  <span>إجابات أخرى ذات صلة</span>'
                    f'  <span class="mj-count-pill">{len(others)}</span>'
                    '</div>'
                )
                if not others:
                    st.caption("هذه هي النتيجة الوحيدة المتاحة ضمن النطاق المحدد.")
                else:
                    for item in others:
                        header = (
                            f"#{int(item['rerank_rank'])} · {ar_raw(item['company'])} "
                            f"({ar_raw(item['country'])}) — {clean_line(item['question'], 62)}"
                        )
                        with st.expander(header):
                            render_related_body(item, dev_mode)
        elif not question.strip():
            render_empty_state()


# =====================================================================
# TAB 2: Knowledge Base Explorer
# =====================================================================

with tab_explorer:
    render_kpi_grid(kb_stats)

    chart_col1, chart_col2 = st.columns(2, gap="medium")
    with chart_col1:
        render_distribution_card(
            "أكثر الدول تغطية (Top 10)",
            metadata["country"].astype(str).value_counts(),
            bar_cls="primary",
            limit=10,
        )
    with chart_col2:
        render_distribution_card(
            "أكثر المجالات تغطية (Top 10)",
            metadata["domain"].astype(str).value_counts(),
            bar_cls="ok",
            limit=10,
        )

    st.html('<div class="mj-section"><span>تصفح قاعدة المعرفة</span></div>')
    with st.container(border=True, key="explorer_table_card"):
        ec1, ec2, ec3 = st.columns([1.2, 1.2, 1.6], gap="small")
        exp_country = ec1.selectbox(
            "تصفية بالدولة",
            options=[ALL_OPTION] + sorted(metadata["country"].dropna().astype(str).unique().tolist()),
            format_func=filter_label,
            key="exp_country",
        )
        exp_domain = ec2.selectbox(
            "تصفية بالمجال",
            options=[ALL_OPTION] + sorted(metadata["domain"].dropna().astype(str).unique().tolist()),
            format_func=filter_label,
            key="exp_domain",
        )
        exp_query = ec3.text_input(
            "بحث نصي داخل الأسئلة أو الإجابات",
            placeholder="اكتب كلمة للبحث...",
            key="exp_query",
        )

        view_df = subset_metadata(metadata, exp_country, exp_domain)
        if exp_query.strip():
            needle = exp_query.strip()
            mask = pd.Series(False, index=view_df.index)
            for col_name in ("question", "answer", "company"):
                if col_name in view_df.columns:
                    mask = mask | view_df[col_name].astype(str).str.contains(needle, case=False, regex=False, na=False)
            view_df = view_df[mask]

        max_rows = 250
        st.caption(f"عرض {min(len(view_df), max_rows):,} من أصل {len(view_df):,} مقطع مطابق.")

        ordered_cols = [c for c in ("company", "domain", "country", "question", "answer", "intent", "id") if c in view_df.columns]
        if not ordered_cols:
            st.info("لا توجد أعمدة قابلة للعرض.")
        else:
            disp = view_df[ordered_cols].head(max_rows).copy()
            for col_name in ("domain", "country", "intent"):
                if col_name in disp.columns:
                    disp[col_name] = disp[col_name].map(ar_raw)
            rename_map = {
                "company": "الشركة",
                "domain": "المجال",
                "country": "الدولة",
                "question": "السؤال",
                "answer": "الإجابة",
                "intent": "النية",
                "id": "FAQ ID",
            }
            disp = disp.rename(columns=rename_map)
            st.dataframe(disp, use_container_width=True, hide_index=True, height=430)


# =====================================================================
# TAB 3: Architecture & Offline Benchmarks
# =====================================================================

with tab_arch:
    render_architecture_tab(
        metadata=metadata,
        kb_stats=kb_stats,
        model_name=EMBEDDING_MODEL,
        top_k=cfg_retrieval_k,
        final_k=cfg_final_k,
        alpha=cfg_alpha,
    )

render_footer()
