import streamlit as st
from rag_engine import build_vector_store, ask_document

st.set_page_config(page_title="RAG Document Analyzer", page_icon="📄", layout="wide")

st.title("📄 Financial & Legal Document Analyzer (RAG)")
st.write("Upload any PDF and get grounded answers with exact page-number citations.")

with st.sidebar:
    st.header("⚙️ Setup")
    api_key = st.text_input("Paste Gemini API Key:", type="password")
    uploaded_pdf = st.file_uploader("Upload PDF File:", type=["pdf"])
    
    if st.button("⚡ Process PDF", type="primary"):
        if not api_key or not uploaded_pdf:
            st.warning("Please enter both API Key and PDF!")
        else:
            with st.spinner("Indexing PDF into FAISS Vector Store..."):
                try:
                    st.session_state.vector_store = build_vector_store(uploaded_pdf, api_key.strip())
                    st.success("PDF Indexed! Ask your questions below.")
                except Exception as e:
                    st.error(f"Error: {e}")

if "vector_store" in st.session_state:
    question = st.text_input("Ask a question about your document:", placeholder="What is the overall conclusion of this document?")
    if st.button("🔍 Ask AI") and question.strip():
        with st.spinner("Searching document..."):
            try:
                answer, source_docs = ask_document(st.session_state.vector_store, question.strip(), api_key.strip())
                st.markdown("### 💡 Answer")
                st.markdown(answer)
                
                with st.expander("📚 View Retrieved Source Chunks"):
                    for i, doc in enumerate(source_docs, start=1):
                        st.markdown(f"**Chunk {i} — Page {doc.metadata['page']}**")
                        st.caption(doc.page_content)
            except Exception as e:
                st.error(f"Error: {e}")
else:
    st.info("👈 Enter your Gemini API Key and upload a PDF in the sidebar to begin.")
