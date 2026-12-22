from html import escape
from pathlib import Path

import pandas as pd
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
FILTER_POOL_K = 500  # candidates searched before filtering by company
ALL = "كل الشركات"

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
.stApp{background:var(--bg);color:var(--ink);direction:rtl}
.block-container{max-width:780px;padding-top:2.5rem}
#MainMenu,footer{visibility:hidden}
header[data-testid="stHeader"]{background:transparent}
h1.title{font-size:2rem;margin:0;padding:0;color:var(--ink)}
.sub{color:var(--muted);margin:.4rem 0 1.5rem}
.stApp label p{color:var(--ink);font-weight:500}
textarea{direction:rtl;text-align:right;font-size:1.05rem!important;line-height:1.8!important;
  background:#fff!important;color:var(--ink)!important}
.stButton button{border-radius:10px;border:1px solid var(--line);background:#fff;color:var(--ink)}
.stButton button:hover{border-color:var(--brand);color:var(--brand)}
.stButton button[kind="primary"]{background:var(--brand);border-color:var(--brand);color:#fff;min-height:48px;font-weight:700}
.answer{background:#fff;border:1px solid var(--line);border-right:5px solid var(--brand);
  border-radius:12px;padding:1.4rem 1.5rem;margin:1.5rem 0 .6rem}
.answer p{font-size:1.2rem;line-height:2;margin:0;color:var(--ink)}
.answer .from{font-size:.85rem;color:var(--muted);margin-top:.9rem;border-top:1px solid var(--line);padding-top:.7rem}
.src{padding:.2rem 0;line-height:1.9;color:var(--ink)}
.src small{color:var(--muted);display:block}
div[data-testid="stExpander"]{background:#fff;border-radius:10px}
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
    companies = pd.read_parquet(metadata_path, columns=["company"])["company"]
    return classifier, retriever, reranker, sorted(companies.dropna().astype(str).unique())


def run_search(question: str, company: str):
    intent = classifier.predict(question)
    if company == ALL:
        candidates = retriever.search(question, top_k=RETRIEVAL_TOP_K)
    else:
        pool = retriever.search(question, top_k=FILTER_POOL_K)
        candidates = [c for c in pool if str(c["company"]) == company][:RETRIEVAL_TOP_K]
    results = (
        reranker.rerank(candidates, predicted_intent=intent, top_k=FINAL_TOP_K)
        if candidates
        else []
    )
    return intent, results


def use_example(text: str):
    st.session_state.question = text


st.markdown(
    '<h1 class="title">كيف يمكننا مساعدتك؟</h1>'
    '<div class="sub">اكتب سؤالك بالعربية، وسنعرض أقرب إجابة من قاعدة الأسئلة الشائعة مع مصدرها.</div>',
    unsafe_allow_html=True,
)

try:
    with st.spinner("جاري تجهيز النظام..."):
        classifier, retriever, reranker, companies = load_system()
except Exception as e:
    st.error(f"تعذّر تحميل النظام. أعد تحميل الصفحة. التفاصيل: {e}")
    st.stop()

with st.sidebar:
    dev_mode = st.toggle("وضع المطوّر")
    st.caption("يعرض درجات التشابه وتصنيف النية ومعرّفات المصادر.")
    if dev_mode:
        st.caption(
            f"{EMBEDDING_MODEL} · FAISS · top {RETRIEVAL_TOP_K} → {FINAL_TOP_K}"
        )

company = st.selectbox("الشركة", [ALL] + companies)
question = st.text_area(
    "سؤالك", key="question", height=110, placeholder="مثال: ما إجراءات إغلاق الحساب؟"
)

for column, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
    column.button(example, on_click=use_example, args=(example,), use_container_width=True)

if st.button("ابحث عن الإجابة", type="primary", use_container_width=True):
    st.session_state.pop("result", None)
    if not question.strip():
        st.warning("اكتب سؤالك أولاً.")
    else:
        try:
            with st.spinner("جاري البحث..."):
                intent, results = run_search(question.strip(), company)
            st.session_state.result = (question.strip(), company, intent, results)
        except Exception as e:
            st.error(f"تعذّر تنفيذ البحث. حاول مرة أخرى. التفاصيل: {e}")

# Show the result only while it still matches the current inputs
result = st.session_state.get("result")
if result and result[:2] == (question.strip(), company):
    _, _, intent, results = result

    if not results:
        st.info("لم نجد إجابة مناسبة. جرّب صياغة أخرى أو اختر «كل الشركات».")
    else:
        best = results[0]
        st.markdown(
            f'<div class="answer"><p>{escape(str(best["answer"]))}</p>'
            f'<div class="from">المصدر: {ar(best["company"])}، {ar(best["country"])} ({ar(best["domain"])})</div></div>',
            unsafe_allow_html=True,
        )

        if company == ALL and len({str(r["company"]) for r in results}) > 1:
            st.warning("النتائج من أكثر من شركة، والرسوم والإجراءات تختلف بينها. اختر شركتك لإجابة أدق.")

        if dev_mode:
            c1, c2, c3 = st.columns(3)
            c1.metric("E5 similarity", f'{best["e5_score"]:.4f}')
            c2.metric("Final score", f'{best["final_score"]:.4f}')
            c3.metric("Intent match", "نعم" if best["intent_match"] else "لا")
            st.caption(f"Predicted intent: {intent}")

        st.markdown("#### أسئلة قريبة من سؤالك")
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
