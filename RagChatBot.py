import warnings
warnings.filterwarnings("ignore")

import os
import pdfplumber
import streamlit as st

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

#api key
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

#page settings
st.set_page_config(
    page_title="RAG Chatbot (OpenAI)",
    layout="wide"
)

st.header("My First RAG Chatbot (OpenAI)")

#sidebar
with st.sidebar:
    st.title("Your Documents")

    files = st.file_uploader(
        "Upload your documents here",
        type="pdf",
        accept_multiple_files=True
    )

#cache vector store (BIG SPEED FIX)
@st.cache_resource
def create_vectorstore(chunks):

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENAI_API_KEY
    )

    vector_store = FAISS.from_texts(chunks, embeddings)

    return vector_store


#main
if files:

    text = ""

    #extract pdf text
    with st.spinner("Reading PDFs..."):

        for file in files:
            with pdfplumber.open(file) as pdf:
                for page in pdf.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text += extracted + "\n"

    #chunking (optimized)
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""],
        chunk_size=500,
        chunk_overlap=50,
    )

    chunks = text_splitter.split_text(text)

    #vector db creation
    with st.spinner("Processing documents..."):
        vector_store = create_vectorstore(chunks)

    #user input
    user_question = st.text_input("Ask a question")

    #format docs
    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])

    #retriever (faster mode)
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    #llm
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.2,
        openai_api_key=OPENAI_API_KEY,
        max_tokens=1000
    )

    #prompt
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful assistant that answers ONLY from the provided context.\n\n"
            "Rules:\n"
            "1. If answer is not in context, say you don't know.\n"
            "2. Do not hallucinate.\n"
            "3. Be concise and structured.\n"
            "4. Summarize long content.\n\n"
            "Context:\n{Context}"
        ),
        ("human", "{question}")
    ])

    #rag chain
    chain = (
        {
            "Context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    #response
    if user_question:
        with st.spinner("Generating answer..."):
            response = chain.invoke(user_question)

        st.subheader("Answer")
        st.write(response)