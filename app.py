import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA

def process_pdf(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)
    return chunks

def embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

def get_llm():
    return ChatGroq(
        groq_api_key="",
        model_name="llama-3.1-8b-instant"
    )

st.set_page_config(page_title="PDF Chatbot", page_icon="📄")

st.title("PDF Chatbot")

file = st.file_uploader("Upload PDF", type="pdf")

if file is not None:

    with open("temp.pdf", "wb") as f:
        f.write(file.read())

    chunks = process_pdf("temp.pdf")

    model = embedding_model()

    vector_store = FAISS.from_documents(chunks, model)

    qa_chain = RetrievalQA.from_chain_type(
        llm=get_llm(),
        chain_type="stuff",
        retriever=vector_store.as_retriever()
    )

    quest = st.text_input("Ask a question about the PDF")

    if quest:
        with st.spinner("Generating answer..."):
            result = qa_chain.invoke({"query": quest})
            answer = result["result"]

        st.write("Answer:", answer)
