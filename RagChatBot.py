import pdfplumber
import streamlit as st
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
import os

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

st.header("My First RAG Chatbot")

with st.sidebar:
    st.title("Your Documents")
    files = st.file_uploader(
    "Upload your documents here",
    type="pdf",
    accept_multiple_files=True
)

#Extract text from the uploaded documents and create a knowledge base
if files:
    text = ""
    for file in files:

        #extract text from the uploaded documents and create a knowledge base

        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                extracted = page.extract_text()

                if extracted:
                    text += extracted + "\n"

    #extract text from the uploaded documents and create a knowledge base

#split text into chunks 

    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""],
        chunk_size=1000,
        chunk_overlap=200,)
    chunks = text_splitter.split_text(text)
    st.write(chunks)

    #generate embeddings for the chunks 

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENAI_API_KEY,
    )

    #store in a vector database
    vector_store = FAISS.from_texts(chunks, embeddings)

    #get user query

    user_question = st.text_input("Ask a question")

    #generate response 
    #question -> embedding -> similarity search -> results to LLM ->  response (CHAIN)

    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])
    
    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4})
    
    #define llm and prompts
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.2, #randommess in the response = bigger the number
        openai_api_key=OPENAI_API_KEY,
        max_tokens=1000,
    )

    #provide the prompts

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant for answering questions based on the following context: {Context}"
        "Guidelines for answering the question:\n"
        "1.If you don't know the answer, say you don't know. Be concise and to the point."
        "2.Answer the question based on the provided context. If the answer is not in the context, say you don't know."
        "3.Include relevant information from the context in your answer. Do not make up information that is not in the context."
        "4.provide complete,well-structured answers based on the provided context."
        "5.Summarize long information from the context to provide a concise answer. If the context contains multiple pieces of information, synthesize them to provide a comprehensive answer."
        "6. If the question is ambiguous, ask for clarification instead of making assumptions."
        "7. if the content mentions related concepts or entities, include that information in your answer to provide a more comprehensive response."),

        ("human", "{question}")
    ])

    chain = (
    {
        "Context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
    )

    if user_question:
        response = chain.invoke({"question": user_question})
        st.write(response)


