import streamlit as st

from config import ENABLE_CROSS_ENCODER, FAST_DEMO_MODE, GENERATION_MODEL
from rag import BISRAGPipeline
from utils import timed_call


st.set_page_config(page_title="BIS Standards Recommender", page_icon="📘", layout="wide")

st.title("BIS Standards Discovery Assistant")
st.caption("Hackathon demo: RAG pipeline for BIS standard recommendation")
st.caption(
    f"Model: `{GENERATION_MODEL}` | Fast mode: `{FAST_DEMO_MODE}` | Cross-encoder: `{ENABLE_CROSS_ENCODER}`"
)

if "pipeline" not in st.session_state:
    st.session_state.pipeline = BISRAGPipeline(top_k=5)

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.subheader("How to use")
    st.markdown(
        "- Enter product details\n"
        "- Click **Recommend Standards**\n"
        "- Review top matches, confidence, and rationale"
    )

query = st.text_area(
    "Describe your product",
    value="I manufacture reinforced concrete blocks using OPC cement and natural aggregates for structural applications.",
    height=120,
)

if st.button("Recommend Standards", type="primary"):
    with st.spinner("Retrieving standards and generating recommendations..."):
        response, latency_ms = timed_call(st.session_state.pipeline.answer, query)
        st.session_state.history.append((response, latency_ms))

if st.session_state.history:
    latest, latency_ms = st.session_state.history[-1]
    col1, col2 = st.columns([1.3, 1.0], gap="large")

    with col1:
        st.subheader("Recommended Standards")
        st.markdown(latest.answer)

    with col2:
        st.subheader("Retrieved Evidence")
        for hit in latest.retrieved:
            st.markdown(
                f"**{hit['standard_id']}** ({hit['category']})\n\n"
                f"{hit['title']}\n\n"
                f"Similarity: `{hit['score']}`"
            )
            st.divider()

    st.subheader("Why these recommendations")
    st.write(latest.rationale)
    st.caption(f"End-to-end response latency: {latency_ms:.2f} ms")
