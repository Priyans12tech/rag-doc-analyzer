📄 Financial & Legal Document Analyzer (RAG)

A Retrieval-Augmented Generation (RAG) web application that indexes multi-page PDF documents into a local vector store and delivers grounded, synthesized answers with exact page-number citations.
🔗 Live Demo: [https://rag-doc-analyzer-7mhxxpubig8un7cvbsyklr.streamlit.app/]

✨ Key Features

• Page-Aware PDF Ingestion: Extracts text page-by-page using PyPDF and splits documents into overlapping semantic chunks (chunk_size=1000, chunk_overlap=200) while preserving exact page metadata.
• Fast Semantic Retrieval: Generates dense embeddings via Google Gemini (gemini-embedding-2) and performs top-k similarity search using FAISS.
• Grounded Citations & Source Verification: Uses Gemini 3.5 Flash Lite to synthesize unified answers with inline [Page X] citations, paired with an expandable source viewer displaying the exact retrieved text chunks.
• BYOK (Bring Your Own Key) Privacy: Processes user-supplied API keys securely in session state without storing credentials server-side.

🛠️ Tech Stack

• LLM & Embeddings: Google Gemini (gemini-3.5-flash-lite, gemini-embedding-2)
• RAG Orchestration: LangChain, RecursiveCharacterTextSplitter
• Vector Database: FAISS (faiss-cpu)
• Frontend & Deployment: Streamlit, Streamlit Community Cloud

🚀 Local Setup & Installation

1. Clone the repository:bash
git clone https://github.com
cd rag-doc-analyzer
Use code with caution.
2. Create and activate a virtual environment:bash
python -m venv venv
# Windows
.\venv\Scripts\Activate.ps1
# Mac/Linux
source venv/bin/activate
Use code with caution.
3. Install dependencies:bash
pip install -r requirements.txt
Use code with caution.
4. Run the application:bash
streamlit run app.py
Use code with caution.
