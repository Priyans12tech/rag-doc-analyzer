import os
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

def build_vector_store(pdf_file, api_key: str):
    os.environ["GOOGLE_API_KEY"] = api_key
    reader = PdfReader(pdf_file)
    
    chunks = []
    metadatas = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            for chunk in splitter.split_text(text):
                chunks.append(chunk)
                metadatas.append({"page": page_num})
                
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
    vector_store = FAISS.from_texts(chunks, embedding=embeddings, metadatas=metadatas)
    return vector_store

def ask_document(vector_store, question: str, api_key: str) -> tuple[str, list]:
    os.environ["GOOGLE_API_KEY"] = api_key
    docs = vector_store.similarity_search(question, k=6)
    
    context = "\n\n".join(
        [f"[Page {d.metadata['page']}]: {d.page_content}" for d in docs]
    )
    
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.2)
    prompt = f"""You are a Senior Document Analyst. Answer the user's question strictly from the context below.
Rules:
1. If the user asks for an overall conclusion or summary, write ONE cohesive, unified executive conclusion (2 short paragraphs) instead of listing page-by-page bullets.
2. For specific factual questions, use concise bullet points.
3. Always cite page numbers like [Page X] naturally inside the sentences.

Context:
{context}

Question: {question}
Answer:"""
    
    response = llm.invoke(prompt)
    
    if isinstance(response.content, list):
        clean_answer = "".join(
            block.get("text", "") for block in response.content if isinstance(block, dict) and block.get("type") == "text"
        )
    else:
        clean_answer = str(response.content)
        
    return clean_answer.strip(), docs
