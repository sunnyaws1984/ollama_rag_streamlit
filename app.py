# Bring in ready-made tools: web page, PDF reader, AI model and database
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient

# Settings: which paper to read and where to save it
PDF_URL = "https://arxiv.org/pdf/1709.02840"
QDRANT_URL = "http://localhost:6333"
COLLECTION = "ml_paper"


# Prepare the database: read the PDF, cut it into small pieces and save them (only once)
@st.cache_resource(show_spinner="Getting the paper ready...")
def get_database():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    if QdrantClient(url=QDRANT_URL).collection_exists(COLLECTION):
        return QdrantVectorStore.from_existing_collection(
            embedding=embeddings, collection_name=COLLECTION, url=QDRANT_URL)
    else:
        pages = PyPDFLoader(PDF_URL).load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        chunks = splitter.split_documents(pages)
        return QdrantVectorStore.from_documents(
            chunks, embeddings, collection_name=COLLECTION, url=QDRANT_URL)


# Web page: show a title and a box to type your question
st.title("🤖 Ask the Machine Learning Paper")
database = get_database()
with st.form("ask"):
    question = st.text_input("💡 Your question:")
    asked = st.form_submit_button("🚀 Ask")

# Answer: find the 3 closest pieces, give them to the AI and show its reply
if asked and question:
    status = st.status("🔎 Step 1 of 2: Searching the paper...")
    pieces = database.similarity_search(question, k=3)
    context = "\n\n".join(piece.page_content for piece in pieces)

    prompt = f"""
    Answer using only this text.
    Text: {context}
    Question: {question}
    """
    status.update(label="🤖 Step 2 of 2: AI is writing the answer...")
    st.subheader("🤖 AI's answer")
    llm = OllamaLLM(model="llama3.2:1b", keep_alive="30m", num_predict=300, num_thread=3)
    answer = st.write_stream(llm.stream(prompt))
    status.update(label="✅ Done!", state="complete")

    with st.expander("📄 What the LLM reads"):
        st.write(context)