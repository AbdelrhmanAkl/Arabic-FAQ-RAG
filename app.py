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
div[data-testid="stTextArea"] div:
