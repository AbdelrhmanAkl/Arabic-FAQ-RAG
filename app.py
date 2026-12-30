from html import escape
from pathlib import Path
from time import perf_counter

import streamlit as st

from src.intent import ArabicFAQIntentClassifier
from src.retrieval import ArabicFAQRetriever
from src.reranking import IntentAwareReranker

BASE_DIR = Path(__file__).resolve().parent
HF_REPO_ID = "AbdelrahmanAkl/Arabic-FAQ-RAG"
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
RETRIEVAL_TOP_K = 10
FINAL_TOP_K = 5
RERANK_ALPHA = 0.03

BRAND = "مُجيب"  # change to the client's name
TAGLINE = "مساعد خدمة العملاء الذكي"

EXAMPLES = ["أريد إغلاق حسابي", "كيف أرقّي باقتي؟", "انقطعت الكهرباء عن منزلي"]


# ---------- Arabic labels ----------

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

_ALL = {**INTENTS, **DOMAINS, **COUNTRIES}


def ar(value) -> str:
    """Arabic label when known, HTML-escaped."""
    return escape(_ALL.get(str(value), str(value)))


# ---------- Styles ----------

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap');
:root{--ink:#18181b;--muted:#63636b;--line:#e4e4e1;--surface:#fff;--soft:#f4f4f2;--brand:#0f766e;--brand-soft:#e6f4f1;--shadow:0 1px 2px rgba(24,24,27,.05),0 8px 24px -16px rgba(24,24,27,.18)}
html,body,.stApp,p,div,textarea,button,input,label,table{font-family:'IBM Plex Sans Arabic',Tahoma,sans-serif}
.stApp{direction:rtl}
.block-container{max-width:780px;padding:3.5rem 1rem 3rem}
#MainMenu,footer{visibility:hidden}
header[data-testid="stHeader"]{background:transparent}
code,pre{direction:ltr;text-align:left}
[data-testid="stCheckbox"] label>span+div{direction:ltr}

.topbar{display:flex;align-items:center;justify-content:space-between;gap:1rem;flex-wrap:wrap;padding-bottom:.9rem;border-bottom:1px solid var(--line)}
.logo{display:flex;align-items:center;gap:.65rem;font-weight:700;font-size:1.1rem}
.mark{width:34px;height:34px;border-radius:9px;background:var(--ink);color:#fff;display:grid;place-items:center}
.logo small{display:block;font-weight:400;font-size:.75rem;color:var(--muted);line-height:1.3}
.status{display:inline-flex;align-items:center;gap:.45rem;font-size:.78rem;color:var(--muted);border:1px solid var(--line);background:var(--surface);border-radius:999px;padding:.2rem .75rem}
.status i{width:7px;height:7px;border-radius:50%;background:#16a34a}
.status.busy i{background:#d97706}
.status.down i{background:#dc2626}

.intro{padding:1.8rem 0 .4rem}
.intro h1{font-size:clamp(1.55rem,4.5vw,2.1rem);font-weight:700;line-height:1.45;letter-spacing:0;margin:0;padding:0}
.intro p{color:var(--muted);margin:.4rem 0 0}

textarea{direction:rtl;text-align:right;font-size:1.05rem!important;line-height:1.8!important}
div[data-testid="stTextArea"] [data-baseweb="textarea"]{background:var(--surface);border:1px solid var(--line);border-radius:12px;box-shadow:var(--shadow)}
div[data-testid="stTextArea"] [data-baseweb="textarea"]:focus-within{border-color:var(--brand);box-shadow:0 0 0 3px var(--brand-soft)}
div[data-testid="stTextArea"] [data-baseweb="base-input"],textarea{background:var(--surface)!important}

.stButton button{border-radius:10px;border:1px solid var(--line);background:var(--surface);color:var(--muted);min-height:40px;transition:border-color .15s,color .15s,background .15s}
.stButton button p{font-size:.85rem}
.stButton button:hover{border-color:var(--brand);color:var(--brand)}
.stButton button[kind="primary"]{background:var(--ink);border-color:var(--ink);color:#fff;min-height:48px}
.stButton button[kind="primary"] p{font-size:.98rem;font-weight:600}
.stButton button[kind="primary"]:hover{background:var(--brand);border-color:var(--brand);color:#fff}

.answer{background:var(--surface);border:1px solid var(--line);border-radius:14px;box-shadow:var(--shadow);overflow:hidden;margin-top:.5rem;animation:rise .25s ease-out}
@keyframes rise{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
@media (prefers-reduced-motion:reduce){.answer{animation:none}}
.answer-head{display:flex;justify-content:space-between;flex-wrap:wrap;gap:.5rem;padding:.75rem 1.25rem;border-bottom:1px solid var(--line);font-size:.8rem;color:var(--muted)}
.answer-head b{color:var(--ink);font-weight:600}
.chip{background:var(--brand-soft);color:var(--brand);border-radius:999px;padding:.05rem .7rem;font-weight:600}
.answer-body{padding:1.25rem;font-size:1.15rem;line-height:2;white-space:pre-wrap;overflow-wrap:anywhere}
.source{display:flex;flex-wrap:wrap;gap:1px;background:var(--line);border-top:1px solid var(--line)}
.source div{flex:1 1 150px;background:var(--soft);padding:.65rem 1.25rem;font-size:.9rem;font-weight:600}
.source small{display:block;font-weight:400;font-size:.72rem;color:var(--muted)}

.section{font-size:.9rem;font-weight:600;margin:.9rem 0 0}
div[data-testid="stExpander"] details{background:var(--surface);border-color:var(--line);border-radius:10px}
.src{line-height:1.9;white-space:pre-wrap;overflow-wrap:anywhere}
.src small{display:block;color:var(--muted);margin-top:.35rem}

.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:.6rem}
.stat{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:.8rem 1rem}
.stat small{display:block;color:var(--muted);font-size:.75rem}
.stat b{font-size:1.35rem;font-weight:600;direction:ltr;unicode-bidi:isolate}

.scroll{direction:ltr;overflow-x:auto;border:1px solid var(--line);border-radius:12px;background:var(--surface)}
.scroll table{width:100%;border-collapse:collapse;font-size:.82rem;direction:ltr;margin:0}
.scroll th,.scroll td{padding:.5rem .75rem;text-align:left;border:0;border-bottom:1px solid var(--line);white-space:nowrap;font-variant-numeric:tabular-nums}
.scroll th{color:var(--muted);font-weight:500;background:var(--soft)}
.scroll tr:last-child td{border-bottom:0}

.steps{display:grid;gap:.5rem}
.step{display:flex;gap:.8rem;align-items:flex-start;background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:.8rem 1rem}
.step em{font-style:normal;width:26px;height:26px;flex:none;border-radius:8px;background:var(--brand-soft);color:var(--brand);display:grid;place-items:center;font-weight:700;font-size:.8rem}
.step small{display:block;color:var(--muted)}
.bar{display:grid;grid-template-columns:minmax(110px,190px) 1fr 52px;gap:.7rem;align-items:center;font-size:.82rem;margin:.45rem 0}
.bar span{height:8px;background:var(--soft);border-radius:99px;overflow:hidden}
.bar i{display:block;height:100%;background:#a1a1aa;border-radius:99px}
.bar.on i{background:var(--brand)}
.bar b{direction:ltr;text-align:left;font-weight:600}
.note{font-size:.8rem;color:var(--muted);line-height:1.8}
.foot{margin-top:2.5rem;padding-top:1rem;border-top:1px solid var(--line);font-size:.78rem;color:var(--muted);display:flex;justify-content:space-between;flex-wrap:wrap;gap:.5rem}
.foot a{color:var(--brand);text-decoration:none}

.stApp{background:#f6f7f7;color:var(--ink)}
[data-testid="stMarkdownContainer"] p,[data-testid="stWidgetLabel"] p{color:inherit}
textarea{color:var(--ink)!important;caret-color:var(--ink)}
textarea::placeholder{color:#8b8b93!important}
.block-container{padding-top:4rem}
.hero{background:radial-gradient(120% 140% at 100% 0,#115e59 0,#12302f 45%,#111418 100%);color:#fff;border-radius:20px;padding:1.4rem 1.6rem 1.8rem;box-shadow:0 20px 40px -24px rgba(15,60,58,.55)}
.hero-top{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:.8rem}
.hero .mark{background:#fff;color:#12302f}
.hero .logo small{color:#b9cfcd}
.hero .status{background:rgba(255,255,255,.08);border-color:rgba(255,255,255,.18);color:#e5efee}
.hero h1{color:#fff;font-size:clamp(1.6rem,5vw,2.25rem);line-height:1.45;margin:1.6rem 0 0;padding:0;letter-spacing:0}
.hero p{color:#c5d8d6;margin:.35rem 0 0}
[role="tab"]{color:var(--muted)}
[role="tab"][aria-selected="true"]{color:var(--brand)}
.react-aria-SelectionIndicator{background:var(--brand)!important}
.stButton button{background:#fff}
.stButton button[kind="primary"]{background:var(--brand);border-color:var(--brand);box-shadow:0 8px 18px -10px rgba(15,118,110,.8)}
.stButton button[kind="primary"]:hover{background:#115e59;border-color:#115e59}
[class*="st-key-ex"] button{border-radius:999px}
[data-testid="stCheckbox"] label[data-selected="true"]>span+div{background:var(--brand)!important}
div[data-testid="stExpander"] summary{color:var(--ink)}
div[data-testid="stExpander"] summary:hover{color:var(--brand)}
[data-testid="stAlertContainer"]{background:#fff8e6!important;color:#7a5200!important;border:1px solid #f2dfa8}
[data-testid="stAlertContainer"] *{color:#7a5200!important}
div[data-testid="stExpander"] summary,div[data-testid="stExpander"] summary:hover{background:#fff!important}
[data-testid="stCheckbox"] label:not([data-selected="true"])>span+div{background:#d4d4d8!important}
div[data-testid="stTextArea"] [data-baseweb="textarea"],div[data-testid="stTextArea"] div:has(>textarea){border-color:var(--line)!important}
div[data-testid="stTextArea"] div:focus-within>textarea{outline:none}
</style>
"""


# ---------- UI components ----------

# Offline results from notebooks/Arabic_FAQ_RAG.ipynb (steps 7F and 7I), 500 test queries.
# These are fixed evaluation figures, not live measurements. Update them if you re-evaluate.
CLASSIFIER_METRICS = (("دقة مصنّف النوايا", "89.6%"), ("Macro F1", "89.5%"), ("أسئلة الاختبار", "500"))
INTENT_ALIGNMENT = (
    ("E5 فقط", 46.6, False),
    ("E5 + BGE reranker", 47.6, False),
    ("E5 + النية المتوقعة", 79.8, True),
    ("E5 + النية الصحيحة (حد أعلى)", 85.2, False),
)


def hero(slot, brand: str, tagline: str, state: str, label: str) -> None:
    slot.html(
        f'<div class="hero"><div class="hero-top"><div class="logo"><div class="mark">{escape(brand.replace("ُ", "")[:1])}</div>'
        f'<div>{escape(brand)}<small>{escape(tagline)}</small></div></div>'
        f'<span class="status {state}" role="status"><i></i>{escape(label)}</span></div>'
        '<h1>كيف يمكننا مساعدتك؟</h1>'
        '<p>اكتب سؤالك بالعربية، وسنعرض أقرب إجابة في قاعدة المعرفة مع مصدرها.</p></div>'
    )


def stat_grid(items) -> None:
    cells = "".join(f'<div class="stat"><small>{escape(k)}</small><b>{escape(v)}</b></div>' for k, v in items)
    st.html(f'<div class="grid">{cells}</div>')


def answer_card(best: dict, intent: str, elapsed_ms: float) -> None:
    source = "".join(
        f"<div><small>{label}</small>{ar(best[key])}</div>"
        for label, key in (("الشركة", "company"), ("المجال", "domain"), ("الدولة", "country"))
    )
    st.html(
        '<div class="answer"><div class="answer-head">'
        f'<span><b>الإجابة</b> · <span class="chip">{ar(intent)}</span></span>'
        f'<span>زمن البحث <bdi dir="ltr">{elapsed_ms:.0f} ms</bdi></span></div>'
        f'<div class="answer-body">{escape(str(best["answer"]))}</div>'
        f'<div class="source">{source}</div></div>'
    )


def result_body(item: dict, dev_mode: bool) -> None:
    html = (
        f'<div class="src">{escape(str(item["answer"]))}'
        f'<small>{ar(item["company"])}، {ar(item["country"])} · {ar(item["domain"])}</small>'
    )
    if dev_mode:
        html += (
            f'<small dir="ltr">ID {escape(str(item["id"]))} | chunk {escape(str(item["chunk_idx"]))} | '
            f'E5 {item["e5_score"]:.4f} | final {item["final_score"]:.4f}</small>'
        )
    st.html(html + "</div>")


def ranking_table(results: list) -> None:
    """How reranking moved each shown result, using the reranker's own fields."""
    rows = "".join(
        f'<tr><td>{r["rerank_rank"]}</td><td>{r["rank"]}</td><td>{r["e5_score"]:.4f}</td>'
        f'<td>+{r["final_score"] - r["e5_score"]:.2f}</td><td>{r["final_score"]:.4f}</td>'
        f'<td>{escape(str(r["id"]))}</td></tr>'
        for r in results
    )
    st.html(
        '<div class="scroll"><table><thead><tr><th>Final rank</th><th>FAISS rank</th><th>E5</th>'
        f'<th>Intent bonus</th><th>Final</th><th>FAQ ID</th></tr></thead><tbody>{rows}</tbody></table></div>'
    )


def about(stats, top_k: int, final_k: int, alpha: float, model: str) -> None:
    st.html('<p class="section">قاعدة المعرفة المحمّلة</p>')
    stat_grid(stats)

    steps = (
        ("تصنيف النية", "TF-IDF (char 3-5) + LinearSVC"),
        ("تمثيل السؤال", model),
        ("استرجاع المرشحين", f"FAISS IndexFlatIP · Top {top_k}"),
        ("إعادة الترتيب", f"final = E5 + {alpha} × intent match · Top {final_k}"),
    )
    st.html('<p class="section">كيف يعمل</p>')
    st.html(
        '<div class="steps">'
        + "".join(
            f'<div class="step"><em>{n}</em><div>{title}<small><bdi dir="ltr">{escape(detail)}</bdi></small></div></div>'
            for n, (title, detail) in enumerate(steps, 1)
        )
        + "</div>"
    )

    st.html('<p class="section">التقييم خارج الخدمة</p>')
    stat_grid(CLASSIFIER_METRICS)
    bars = "".join(
        f'<div class="bar {"on" if on else ""}"><div>{escape(name)}</div><span><i style="width:{value}%"></i></span><b>{value}%</b></div>'
        for name, value, on in INTENT_ALIGNMENT
    )
    st.html(
        f'<p class="section">تطابق النية في أول 3 نتائج غير مكررة</p>{bars}'
        '<p class="note">يقيس تطابق نوع الطلب فقط، وليس صحة الإجابة. المصدر: دفتر التقييم في المستودع.</p>'
    )

    st.html('<p class="section">أنواع الطلبات</p>')
    st.html('<div class="note">' + " · ".join(INTENTS.values()) + "</div>")
    st.html(
        '<p class="section">حدود النظام</p><div class="note">الإجابات منقولة من قاعدة المعرفة دون توليد نص جديد. '
        "لا يوجد حد أدنى للتشابه، لذلك قد تظهر أقرب نتيجة حتى لو كان السؤال خارج النطاق. "
        "كل سؤال يُعالج مستقلاً عن السابق.</div>"
    )


def footer(brand: str) -> None:
    st.html(
        f'<div class="foot"><span>{escape(brand)} · استرجاع دلالي للأسئلة الشائعة</span>'
        '<a href="https://github.com/AbdelrhmanAkl/Arabic-FAQ-RAG" target="_blank" rel="noopener">GitHub</a></div>'
    )


# ---------- App ----------

st.set_page_config(page_title="المساعد العربي للأسئلة الشائعة", page_icon="💬", layout="centered")
st.html(CSS)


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


def run_search(question: str):
    intent = classifier.predict(question)
    candidates = retriever.search(question, top_k=RETRIEVAL_TOP_K)
    results = reranker.rerank(candidates, predicted_intent=intent, top_k=FINAL_TOP_K)
    return intent, results


def use_example(text: str):
    st.session_state.question = text
    st.session_state.run_now = True


@st.cache_data(show_spinner=False)
def knowledge_base_stats(_metadata):
    """Counts read from the loaded metadata (the leading underscore skips hashing)."""
    return [
        ("المقاطع المفهرسة", f"{len(_metadata):,}"),
        ("الشركات", f"{_metadata['company'].nunique():,}"),
        ("المجالات", f"{_metadata['domain'].nunique():,}"),
        ("الدول", f"{_metadata['country'].nunique():,}"),
    ]


def show_error(message: str, error: Exception):
    st.error(message, icon=":material/error:")
    with st.expander("التفاصيل التقنية"):
        st.code(f"{type(error).__name__}: {error}", language=None)


def render_results(intent, results, elapsed_ms):
    if not results:
        st.info("لم نجد إجابة مناسبة. جرّب صياغة أخرى.", icon=":material/search_off:")
        return

    best = results[0]
    answer_card(best, intent, elapsed_ms)

    if len({str(r["company"]) for r in results}) > 1:
        st.warning(
            "النتائج من أكثر من شركة، والرسوم والإجراءات تختلف بينها. تأكد من اسم الشركة في المصدر.",
            icon=":material/info:",
        )

    dev_mode = st.toggle("وضع المطوّر", key="dev_mode")
    if dev_mode:
        stat_grid([
            ("E5 similarity", f'{best["e5_score"]:.4f}'),
            ("Final score", f'{best["final_score"]:.4f}'),
            ("Intent match", "نعم" if best["intent_match"] else "لا"),
        ])
        st.caption(f"Predicted intent: {intent}")
        ranking_table(results)

    st.html('<p class="section">أسئلة قريبة من سؤالك</p>')
    for item in results:
        title = str(item["question"])
        with st.expander(title if len(title) <= 80 else title[:80] + "…"):
            result_body(item, dev_mode)


header = st.empty()
hero(header, BRAND, TAGLINE, "busy", "جاري تجهيز النظام")

try:
    with st.spinner("جاري تجهيز النظام... قد يستغرق التشغيل الأول بضع دقائق."):
        classifier, retriever, reranker = load_system()
except Exception as e:
    hero(header, BRAND, TAGLINE, "down", "النظام غير متاح")
    show_error("تعذّر تحميل النظام. أعد تحميل الصفحة.", e)
    st.stop()

hero(header, BRAND, TAGLINE, "ready", "النظام جاهز")

search_tab, about_tab = st.tabs([":material/search: البحث", ":material/info: عن النظام"])

with search_tab:
    question = st.text_area(
        "سؤالك", key="question", height=100, label_visibility="collapsed",
        placeholder="مثال: كيف أسترجع المبلغ بعد فشل عملية الدفع؟",
    )
    search_clicked = st.button(
        "ابحث عن الإجابة", type="primary", icon=":material/search:", use_container_width=True
    )

    for i, (column, example) in enumerate(zip(st.columns(len(EXAMPLES)), EXAMPLES)):
        column.button(example, key=f"ex{i}", on_click=use_example, args=(example,), use_container_width=True)

    if search_clicked or st.session_state.pop("run_now", False):
        st.session_state.pop("search_result", None)
        if not question.strip():
            st.warning("اكتب سؤالك أولاً.", icon=":material/edit:")
        else:
            try:
                with st.spinner("جاري البحث..."):
                    started = perf_counter()
                    intent, results = run_search(question.strip())
                    elapsed_ms = (perf_counter() - started) * 1000
                st.session_state.search_result = {
                    "question": question.strip(), "intent": intent,
                    "results": results, "elapsed_ms": elapsed_ms,
                }
            except Exception as e:
                show_error("تعذّر تنفيذ البحث. حاول مرة أخرى.", e)

    # Show the result only while it still matches the current inputs
    result = st.session_state.get("search_result")
    if result and result["question"] == question.strip():
        render_results(result["intent"], result["results"], result["elapsed_ms"])

with about_tab:
    about(
        knowledge_base_stats(retriever.metadata),
        RETRIEVAL_TOP_K, FINAL_TOP_K, RERANK_ALPHA, EMBEDDING_MODEL,
    )

footer(BRAND)
