from html import escape
from pathlib import Path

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

AR = {
    "account or subscription management (upgrade, renewal, closing)": "إدارة الحساب أو الاشتراك",
    "product or plan details (specs, what is included)": "تفاصيل المنتج أو الباقة",
    "troubleshooting a problem with the product or service": "حل مشكلة في الخدمة",
    "electricity utility": "مرافق الكهرباء",
    "retail bank": "بنك تجزئة",
    "the United Arab Emirates": "الإمارات",
    "Iraq": "العراق",
    "Egypt": "مصر",
    "Saudi Arabia": "السعودية",
}

BRAND = "مُجيب"  # change to the client's name
TAGLINE = "مساعد خدمة العملاء الذكي"

EXAMPLES = ["أريد إغلاق حسابي", "كيف أرقّي باقتي؟", "انقطعت الكهرباء عن منزلي"]


def ar(value) -> str:
    """Arabic label when known, HTML-escaped."""
    return escape(AR.get(str(value), str(value)))


st.set_page_config(page_title="المساعد العربي للأسئلة الشائعة", page_icon="💬", layout="centered")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;700&display=swap');
:root{--ink:#10302e;--muted:#5d7371;--brand:#0f766e;--line:#d5e2e0;--bg:#f5f8f8}
html,body,.stApp,p,div,textarea,button,input,label{font-family:'IBM Plex Sans Arabic',Tahoma,sans-serif}
.stApp{background:#fafbfb;color:var(--ink);direction:rtl}
.block-container{max-width:680px;padding-top:12vh;padding-bottom:3rem}
#MainMenu,footer{visibility:hidden}
header[data-testid="stHeader"]{background:transparent}
.title{font-size:2.1rem;font-weight:700;text-align:center;line-height:1.5}
.sub{color:var(--muted);text-align:center;margin-bottom:1.6rem}
textarea{direction:rtl;text-align:right;font-size:1.05rem!important;line-height:1.8!important;background:#fff!important;color:var(--ink)!important}
.stButton button{border-radius:999px;border:1px solid var(--line);background:transparent;color:var(--muted)}
.stButton button p{font-size:.85rem}
.stButton button:hover{border-color:var(--brand);color:var(--brand)}
.stButton button[kind="primary"]{background:var(--brand);border-color:var(--brand);color:#fff;border-radius:10px;min-height:46px}
.stButton button[kind="primary"] p{font-size:1rem;font-weight:700}
.answer{background:#fff;border:1px solid var(--line);border-radius:14px;padding:1.5rem;margin:2rem 0 1rem}
.answer p{font-size:1.2rem;line-height:2;margin:0;color:var(--ink)}
.answer .from{font-size:.85rem;color:var(--muted);margin-top:1rem}
.src{line-height:1.9;color:var(--ink)}
.src small{color:var(--muted);display:block}
div[data-testid="stExpander"] details{background:#fff;border-color:var(--line);border-radius:10px}
.stApp{background:linear-gradient(180deg,#eef0ff 0,#f6f9fc 60%)}
.block-container{max-width:820px;padding-top:3rem}
.hero{background:linear-gradient(125deg,#312e81,#6d28d9 50%,#0d9488);border-radius:24px;padding:2.4rem 1.5rem;text-align:center;box-shadow:0 18px 40px rgba(76,29,149,.25);margin-bottom:1rem}
.hero .brand{display:inline-block;background:#fbbf24;color:#3b1d00;font-weight:700;border-radius:8px;padding:.15rem .9rem}
.hero .title{color:#fff;margin-top:.8rem}
.hero .sub{color:#e0e7ff;margin:0}
textarea{border-radius:12px!important}
div[data-testid="stTextArea"] [data-baseweb="textarea"]{border:2px solid #c4b5fd;border-radius:14px}
.stButton button[kind="primary"]{background:linear-gradient(90deg,#6d28d9,#0d9488);border:0;border-radius:12px;min-height:52px}
.stButton button[kind="primary"]:hover{color:#fff;filter:brightness(1.1)}
.st-key-ex0 button{background:#ede9fe;border-color:#c4b5fd;color:#5b21b6}
.st-key-ex1 button{background:#ccfbf1;border-color:#5eead4;color:#115e59}
.st-key-ex2 button{background:#fef3c7;border-color:#fcd34d;color:#92400e}
.features{display:flex;flex-wrap:wrap;gap:.8rem;margin-top:2rem}
.feature{flex:1 1 200px;background:#fff;border-radius:16px;padding:1.1rem;border-top:5px solid;box-shadow:0 6px 18px rgba(49,46,129,.08)}
.feature b{display:block;color:#1e1b4b}
.feature span{font-size:.88rem;color:var(--muted)}
.answer{border:0;border-right:6px solid #0d9488;box-shadow:0 10px 28px rgba(13,148,136,.15)}
.answer .tag{display:inline-block;background:#ccfbf1;color:#115e59;font-weight:700;font-size:.8rem;border-radius:999px;padding:.1rem .8rem;margin-bottom:.6rem}
</style>
""",
    unsafe_allow_html=True,
)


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


st.markdown(
    f'<div class="hero"><div class="brand">{BRAND}</div>'
    f'<div class="title">{TAGLINE}</div>'
    '<div class="sub">اسأل بالعربية، وتصلك أقرب إجابة مع مصدرها.</div></div>',
    unsafe_allow_html=True,
)

try:
    with st.spinner("جاري تجهيز النظام..."):
        classifier, retriever, reranker = load_system()
except Exception as e:
    st.error(f"تعذّر تحميل النظام. أعد تحميل الصفحة. التفاصيل: {e}")
    st.stop()

question = st.text_area(
    "سؤالك", key="question", height=100, label_visibility="collapsed",
    placeholder="اكتب سؤالك هنا...",
)
search_clicked = st.button("ابحث عن الإجابة", type="primary", use_container_width=True)

for i, (column, example) in enumerate(zip(st.columns(len(EXAMPLES)), EXAMPLES)):
    column.button(example, key=f"ex{i}", on_click=use_example, args=(example,), use_container_width=True)

if search_clicked or st.session_state.pop("run_now", False):
    st.session_state.pop("result", None)
    if not question.strip():
        st.warning("اكتب سؤالك أولاً.")
    else:
        try:
            with st.spinner("جاري البحث..."):
                intent, results = run_search(question.strip())
            st.session_state.result = (question.strip(), intent, results)
        except Exception as e:
            st.error(f"تعذّر تنفيذ البحث. حاول مرة أخرى. التفاصيل: {e}")

if not st.session_state.get("result"):
    cards = [
        ("#7c3aed", "يفهم المعنى", "يبحث بمعنى السؤال، وليس بالكلمات فقط."),
        ("#0d9488", "يحدد نوع الطلب", "يصنّف السؤال ليرتّب النتائج الأنسب أولاً."),
        ("#f59e0b", "يعرض المصدر", "كل إجابة معها اسم الشركة والمجال."),
    ]
    st.markdown(
        '<div class="features">'
        + "".join(f'<div class="feature" style="border-top-color:{c}"><b>{t}</b><span>{d}</span></div>' for c, t, d in cards)
        + "</div>",
        unsafe_allow_html=True,
    )

# Show the result only while it still matches the current inputs
result = st.session_state.get("result")
if result and result[0] == question.strip():
    _, intent, results = result

    if not results:
        st.info("لم نجد إجابة مناسبة. جرّب صياغة أخرى.")
    else:
        best = results[0]
        st.markdown(
            f'<div class="answer"><div class="tag">الإجابة</div><p>{escape(str(best["answer"]))}</p>'
            f'<div class="from">المصدر: {ar(best["company"])}، {ar(best["country"])} ({ar(best["domain"])})</div></div>',
            unsafe_allow_html=True,
        )

        if len({str(r["company"]) for r in results}) > 1:
            st.warning("النتائج من أكثر من شركة، والرسوم والإجراءات تختلف بينها. تأكد من اسم الشركة في المصدر.")

        dev_mode = st.session_state.get("dev_mode", False)
        if dev_mode:
            c1, c2, c3 = st.columns(3)
            c1.metric("E5 similarity", f'{best["e5_score"]:.4f}')
            c2.metric("Final score", f'{best["final_score"]:.4f}')
            c3.metric("Intent match", "نعم" if best["intent_match"] else "لا")
            st.caption(f"Predicted intent: {intent}")

        st.caption("أسئلة قريبة من سؤالك")
        for item in results:
            title = str(item["question"])
            with st.expander(title if len(title) <= 80 else title[:80] + "…"):
                details = (
                    f'<div class="src">{escape(str(item["answer"]))}'
                    f'<small>{ar(item["company"])}، {ar(item["country"])}</small>'
                )
                if dev_mode:
                    details += (
                        f'<small dir="ltr">ID {escape(str(item["id"]))} | chunk {escape(str(item["chunk_idx"]))} | '
                        f'E5 {item["e5_score"]:.4f} | final {item["final_score"]:.4f}</small>'
                    )
                st.markdown(details + "</div>", unsafe_allow_html=True)

        st.toggle("وضع المطوّر", key="dev_mode")
