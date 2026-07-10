import os
import streamlit as st
import json

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA

# Load configuration from appsettings.json
def load_settings():
    with open("appsettings.json", "r") as f:
        return json.load(f)

config = load_settings()

def process_pdf(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config["text_splitter"]["chunk_size"],
        chunk_overlap=config["text_splitter"]["chunk_overlap"]
    )

    chunks = text_splitter.split_documents(documents)
    return chunks

def embedding_model():
    return HuggingFaceEmbeddings(
        model_name=config["embeddings"]["model_name"]
    )

def get_llm():
    return ChatGroq(
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
        model_name=config["groq"]["model_name"]
    )

st.set_page_config(page_title=config["app"]["title"], page_icon=config["app"]["page_icon"])

st.title(config["app"]["title"])

file = st.file_uploader("Upload PDF", type=config["file"]["upload_type"])

if file is not None:

    with open(config["file"]["temp_pdf_path"], "wb") as f:
        f.write(file.read())

    chunks = process_pdf(config["file"]["temp_pdf_path"])

    model = embedding_model()

    vector_store = FAISS.from_documents(chunks, model)

    qa_chain = RetrievalQA.from_chain_type(
        llm=get_llm(),
        chain_type=config["retrieval"]["chain_type"],
        retriever=vector_store.as_retriever()
    )

    quest = st.text_input("Ask a question about the PDF")

    if quest:
        with st.spinner("Generating answer..."):
            result = qa_chain.invoke({"query": quest})
            answer = result["result"]

        st.write("Answer:", answer)
