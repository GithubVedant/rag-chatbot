# app.py — RAG Chatbot (FINAL working version)
# Run with: streamlit run app.py

import streamlit as st
import tempfile, os, pickle
from loader import load_file, load_url
from vectorstore import VectorStore
from rag import ask, summarize

CHUNKS_FILE = "chunks_cache.pkl"

st.set_page_config(page_title="RAG Chatbot", page_icon="🧠", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; background: #F0F4F8; }
.rag-header { background: linear-gradient(135deg, #0F2027, #203A43, #2C5364);
    padding: 1.8rem 2.5rem; border-radius: 16px; margin-bottom: 1.5rem; color: white; }
.rag-header h1 { margin: 0; font-size: 2rem; font-weight: 700; }
.rag-header p  { margin: 0.3rem 0 0; opacity: 0.8; font-size: 0.9rem; }
.chat-user { background: #2C5364; color: white; padding: 10px 16px;
    border-radius: 18px 18px 4px 18px; margin: 6px 0 6px 20%; font-size: 0.92rem; }
.chat-bot { background: white; color: #1A1A2E; padding: 12px 16px;
    border-radius: 18px 18px 18px 4px; margin: 6px 20% 6px 0; font-size: 0.92rem;
    border: 1px solid #DDE6F0; box-shadow: 0 2px 6px rgba(0,0,0,0.06); }
.source-chip { display: inline-block; background: #E8F0FE; color: #1A56A0;
    padding: 3px 10px; border-radius: 12px; font-size: 0.78rem;
    font-weight: 500; margin: 2px; border: 1px solid #C5D8F5; }
.score-bar { height: 6px; border-radius: 3px; background: #E0E8F0; margin: 4px 0 10px; }
.score-fill { height: 6px; border-radius: 3px; background: linear-gradient(90deg,#2C5364,#2E75B6); }
.doc-card { background: white; border-radius: 10px; padding: 10px 14px;
    border-left: 4px solid #2C5364; margin-bottom: 8px; font-size: 0.85rem; }
.stat-box { background: white; border-radius: 10px; padding: 12px 16px;
    text-align: center; box-shadow: 0 2px 6px rgba(0,0,0,0.06); }
.stat-box h2 { margin: 0; font-size: 1.8rem; font-weight: 700; color: #2C5364; }
.stat-box p  { margin: 2px 0 0; color: #888; font-size: 0.78rem; }
.summary-box { background: white; border-radius: 12px; padding: 1.5rem;
    border-left: 4px solid #2E75B6; font-size: 0.92rem; line-height: 1.8; color: #333; }
div[data-testid="stSidebar"] { background: #E2EAF2; }
.stButton > button { border-radius: 8px !important; font-weight: 500 !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="rag-header">
    <h1>🧠 RAG Chatbot</h1>
    <p>Upload documents or paste a URL → Ask questions → Get answers with sources</p>
</div>
""", unsafe_allow_html=True)

# ── Chunk persistence helpers ─────────────────────────────────
def save_chunks(chunks):
    with open(CHUNKS_FILE, "wb") as f:
        pickle.dump(chunks, f)

def load_chunks():
    if os.path.exists(CHUNKS_FILE):
        with open(CHUNKS_FILE, "rb") as f:
            return pickle.load(f)
    return []

def build_store(chunks) -> VectorStore:
    vs = VectorStore()
    if chunks:
        vs.add_chunks(chunks)
    return vs

# ── Session State ─────────────────────────────────────────────
if "chat_history" not in st.session_state: st.session_state.chat_history = []
if "sources_map"  not in st.session_state: st.session_state.sources_map  = {}
if "doc_list"     not in st.session_state: st.session_state.doc_list     = []
if "summary"      not in st.session_state: st.session_state.summary      = ""

# Always load chunks from file — survives reruns
all_chunks = load_chunks()

def process_question(question: str):
    chunks = load_chunks()
    if not chunks:
        st.error("No documents loaded. Please upload and click ➕ Load Files.")
        return
    vs = build_store(chunks)
    with st.spinner("Searching and generating answer..."):
        try:
            clean_history = [
                m for m in st.session_state.chat_history
                if m["role"] in ("user", "model") and isinstance(m["content"], str)
            ]
            result = ask(question, vs, clean_history)
            st.session_state.chat_history.append({"role": "user",  "content": question})
            model_idx = len(st.session_state.chat_history)
            st.session_state.chat_history.append({"role": "model", "content": result["answer"]})
            st.session_state.sources_map[model_idx] = result["sources"]
            st.rerun()
        except Exception as e:
            st.error(f"Error: {e}")

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📂 Knowledge Base")
    uploaded = st.file_uploader(
        "Upload Documents", type=["pdf", "txt", "docx"],
        accept_multiple_files=True
    )

    if st.button("➕ Load Files", use_container_width=True):
        if not uploaded:
            st.warning("Please select files first.")
        else:
            existing = load_chunks()
            total = 0
            for file in uploaded:
                if file.name not in st.session_state.doc_list:
                    suffix = os.path.splitext(file.name)[1]
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(file.getbuffer())
                        tmp_path = tmp.name
                    try:
                        chunks = load_file(tmp_path)
                        existing.extend(chunks)
                        st.session_state.doc_list.append(file.name)
                        total += len(chunks)
                    except Exception as e:
                        st.error(f"❌ {file.name}: {e}")
                    finally:
                        try: os.unlink(tmp_path)
                        except: pass
                else:
                    st.info(f"{file.name} already loaded.")
            if total > 0:
                save_chunks(existing)   # persist to file
                st.session_state.summary = ""
                st.success(f"✅ Loaded {total} chunks! Ready to chat.")
                st.rerun()

    st.markdown("---")
    st.markdown("### 🌐 Load from URL")
    url_input = st.text_input("Website URL", placeholder="https://example.com")
    if st.button("🔗 Load URL", use_container_width=True):
        if not url_input.strip():
            st.warning("Enter a URL first.")
        elif url_input in st.session_state.doc_list:
            st.info("Already loaded.")
        else:
            with st.spinner("Scraping..."):
                try:
                    chunks = load_url(url_input)
                    existing = load_chunks()
                    existing.extend(chunks)
                    save_chunks(existing)
                    st.session_state.doc_list.append(url_input)
                    st.session_state.summary = ""
                    st.success(f"✅ Loaded {len(chunks)} chunks!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error: {e}")

    st.markdown("---")
    st.markdown("### 📚 Loaded Documents")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f'<div class="stat-box"><h2>{len(st.session_state.doc_list)}</h2><p>Sources</p></div>',
                    unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-box"><h2>{len(all_chunks)}</h2><p>Chunks</p></div>',
                    unsafe_allow_html=True)
    for src in st.session_state.doc_list:
        short = src if len(src) < 32 else src[:29] + "..."
        st.markdown(f'<div class="doc-card">📄 {short}</div>', unsafe_allow_html=True)

    if len(all_chunks) > 0:
        st.success(f"✅ {len(all_chunks)} chunks ready")
    else:
        st.warning("⚠️ No chunks loaded yet")

    if st.button("🗑 Clear All", use_container_width=True):
        if os.path.exists(CHUNKS_FILE):
            os.remove(CHUNKS_FILE)
        st.session_state.chat_history = []
        st.session_state.sources_map  = {}
        st.session_state.doc_list     = []
        st.session_state.summary      = ""
        st.rerun()

# ── Tabs ──────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["💬 Chat", "📋 Document Summary"])

with tab1:
    if not st.session_state.doc_list:
        st.info("👆 Upload documents from the sidebar then click ➕ Load Files.")
    else:
        st.caption(f"📊 {len(all_chunks)} chunks from {len(st.session_state.doc_list)} doc(s) — ready!")

        st.markdown("**💡 Suggested questions:**")
        sc1, sc2, sc3 = st.columns(3)
        for col, sugg in zip([sc1, sc2, sc3], [
            "What is this document about?",
            "Summarize the key points",
            "What are the main conclusions?"
        ]):
            with col:
                if st.button(sugg, use_container_width=True):
                    process_question(sugg)

        st.markdown("---")

        for idx, msg in enumerate(st.session_state.chat_history):
            if msg["role"] == "user":
                st.markdown(f'<div class="chat-user">🧑 {msg["content"]}</div>',
                            unsafe_allow_html=True)
            elif msg["role"] == "model":
                st.markdown(f'<div class="chat-bot">🧠 {msg["content"]}</div>',
                            unsafe_allow_html=True)
                sources = st.session_state.sources_map.get(idx, [])
                if sources:
                    with st.expander(f"📎 {len(sources)} source(s) used"):
                        for src in sources:
                            pct = int(src["score"] * 100)
                            st.markdown(f"""
                            <span class="source-chip">📄 {src['source']}</span>
                            <span class="source-chip">§ {src['page']}</span>
                            <span class="source-chip">🎯 {pct}%</span>
                            <div class="score-bar">
                              <div class="score-fill" style="width:{pct}%"></div>
                            </div>
                            <small style="color:#666">{src['text'][:200]}...</small>
                            <hr style="margin:6px 0">
                            """, unsafe_allow_html=True)

        st.markdown("---")
        cq, cb, cc = st.columns([6, 1, 1])
        with cq:
            question = st.text_input("", placeholder="Ask a question about your documents...",
                                     label_visibility="collapsed", key="q_input")
        with cb:
            if st.button("Ask 🔍", use_container_width=True):
                if question.strip():
                    process_question(question)
        with cc:
            if st.button("Clear 🗑", use_container_width=True):
                st.session_state.chat_history = []
                st.session_state.sources_map  = {}
                st.rerun()

with tab2:
    if not st.session_state.doc_list:
        st.info("👆 Load documents first.")
    else:
        st.markdown(f"**Documents:** {', '.join(st.session_state.doc_list)}")
        st.markdown(f"**Total chunks:** {len(all_chunks)}")
        st.markdown("---")
        if st.button("🤖 Generate Summary", type="primary", use_container_width=True):
            chunks = load_chunks()
            vs = build_store(chunks)
            with st.spinner("Summarizing all documents..."):
                try:
                    st.session_state.summary = summarize(vs)
                except Exception as e:
                    st.error(f"Error: {e}")
        if st.session_state.summary:
            st.markdown(
                f'<div class="summary-box">{st.session_state.summary.replace(chr(10),"<br>")}</div>',
                unsafe_allow_html=True)
            st.download_button("⬇ Download Summary", st.session_state.summary,
                               "summary.txt", use_container_width=True)
