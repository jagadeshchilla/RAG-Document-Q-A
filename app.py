import streamlit as st  
import os

from langchain_groq import ChatGroq
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader

from dotenv import load_dotenv
load_dotenv()

## Load API keys safely (avoid assigning None to os.environ)
openai_api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPEN_API_KEY")
groq_api_key = os.getenv("GROQ_API_KEY")

if openai_api_key:
    os.environ["OPENAI_API_KEY"] = openai_api_key
if groq_api_key:
    os.environ["GROQ_API_KEY"] = groq_api_key

llm=ChatGroq(groq_api_key=groq_api_key,model_name="llama-3.1-8b-instant")

prompt_template=ChatPromptTemplate.from_template(
    """
    Answer the question based only on the provided context only.
    please provide the most accurate response based on the question.
    <context>
    {context}
    </context>
    Question: {input}
    """
)

def create_vector_embeddings():
    if "vectors" not in st.session_state:
        st.session_state.embeddings = OpenAIEmbeddings()
        base_dir = os.path.dirname(__file__)
        data_dir = os.path.join(base_dir, "research_papers")
        st.session_state.loader = PyPDFDirectoryLoader(data_dir)
        st.session_state.docs = st.session_state.loader.load()
        st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        st.session_state.final_documents = st.session_state.text_splitter.split_documents(st.session_state.docs[:50])
        st.session_state.vectors = FAISS.from_documents(st.session_state.final_documents, st.session_state.embeddings)

user_prompt=st.chat_input("Enter your question from the research papers")

if st.button("Document Embedding"):
    create_vector_embeddings()
    st.success("Document Embedding created successfully")


import time
if user_prompt:
    if "vectors" not in st.session_state:
        st.warning("Please click 'Document Embedding' first to create the vector store.")
    else:
        doc_chain = create_stuff_documents_chain(llm, prompt_template)
        retriever = st.session_state.vectors.as_retriever()
        retrieval_chain = create_retrieval_chain(retriever, doc_chain)

    start=time.process_time()
    if "vectors" in st.session_state:
        response = retrieval_chain.invoke({"input": user_prompt})
        print("Response time: ", time.process_time()-start)
        st.write(response["answer"]) 


    ## with strreamlit expander
    if "vectors" in st.session_state:
        with st.expander("Document similarity search"):
            for i, doc in enumerate(response["context"]):
                st.write(doc.page_content)
                st.write('--------------------------------')




