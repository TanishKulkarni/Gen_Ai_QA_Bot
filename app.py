import streamlit as st
import tempfile

from langchain_classic.document_loaders import PyPDFLoader, TextLoader
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_classic.embeddings import HuggingFaceEmbeddings
from langchain_classic.vectorstores import FAISS

from langchain_classic.chains import RetrievalQA
from langchain_classic.llms import HuggingFacePipeline

from transformers import pipeline


# Page Configuration

st.set_page_config(
    page_title="Document QA System",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Document Question Answering System")
st.markdown("Upload a document and ask questions based on its content.")


# Cache Models

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

@st.cache_resource
def load_llm():
    pipe = pipeline(
        "text2text-generation",
        model="google/flan-t5-small",
        max_length=512,
        temperature=0
    )
    return HuggingFacePipeline(pipeline=pipe)

# Document Processing

def load_document(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(uploaded_file.read())
        file_path = tmp_file.name

    if uploaded_file.name.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    else:
        loader = TextLoader(file_path)

    return loader.load()

def process_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    embeddings = load_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)

    return vectorstore


# QA Chain

def create_qa_chain(vectorstore):
    retriever = vectorstore.as_retriever()

    llm = load_llm()

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )

    return qa_chain


# Session State

if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

if "history" not in st.session_state:
    st.session_state.history = []


# Sidebar Upload

st.sidebar.header("📂 Upload Document")
uploaded_file = st.sidebar.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])

if uploaded_file:
    with st.spinner("Processing document..."):
        documents = load_document(uploaded_file)
        vectorstore = process_documents(documents)
        st.session_state.qa_chain = create_qa_chain(vectorstore)

    st.sidebar.success("✅ Document processed successfully!")


# Question Input

query = st.text_input("💬 Ask a question:")

if query and st.session_state.qa_chain:
    with st.spinner("Generating answer..."):
        result = st.session_state.qa_chain(query)

        answer = result["result"]
        sources = result["source_documents"]

        # Store history
        st.session_state.history.append((query, answer))

        # Display Answer
        st.subheader("✅ Answer")
        st.write(answer)

        # Show Sources
        with st.expander("📚 Source Context"):
            for doc in sources:
                st.write(doc.page_content[:300])
                st.write("---")


# Chat History

if st.session_state.history:
    st.subheader("🕘 Chat History")

    for q, a in reversed(st.session_state.history):
        st.markdown(f"**Q:** {q}")
        st.markdown(f"**A:** {a}")
        st.markdown("---")