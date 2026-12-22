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
    '<div class="title">كيف يمكننا مساعدتك؟</div>'
    '<div class="sub">اكتب سؤالك بالعربية، وستصلك أقرب إجابة مع مصدرها.</div>',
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

for column, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
    column.button(example, on_click=use_example, args=(example,), use_container_width=True)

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

# Show the result only while it still matches the current inputs
result = st.session_state.get("result")
if result and result[0] == question.strip():
    _, intent, results = result

    if not results:
        st.info("لم نجد إجابة مناسبة. جرّب صياغة أخرى.")
    else:
        best = results[0]
        st.markdown(
            f'<div class="answer"><p>{escape(str(best["answer"]))}</p>'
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
