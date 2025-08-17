import os
import cassio
import streamlit as st 
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain.vectorstores import Cassandra
from langchain.indexes.vectorstore import VectorStoreIndexWrapper
from dotenv import load_dotenv
load_dotenv()

os.environ['HF_TOKEN']=os.getenv('HF_TOKEN')

ASTRA_DB_APPLICATION_TOKEN=''
ASTRA_DB_ID=''

st.title('RAG Que & Ans with ASTRA DB')
api_key=st.sidebar.text_input('enter your groq api key',type='password')

if api_key:
    llm=ChatGroq(model='meta-llama/llama-4-maverick-17b-128e-instruct',groq_api_key=api_key)

uploaded_files=st.file_uploader("uplaod ur file",type='pdf',accept_multiple_files=True)

if uploaded_files:
    documents=[]
    for uploaded_files in uploaded_files:
        temppdf=f"./temp.pdf"
        with open(temppdf,'wb') as file:
            file.write(uploaded_files.getvalue())
            file_name=uploaded_files.name

            loader=PyPDFLoader(temppdf)
            docs=loader.load()
            documents.extend(docs)

        splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=100)
        embedding=HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
        cassio.init(token=ASTRA_DB_APPLICATION_TOKEN, database_id=ASTRA_DB_ID)
        astra_vector_store = Cassandra(embedding=embedding,table_name="rag_mini_demo",session=None,keyspace=None,)
        docs=splitter.split_documents(documents)
        astra_vector_store.add_texts([doc.page_content for doc in docs[:50]])

        astra_vector_index = VectorStoreIndexWrapper(vectorstore=astra_vector_store)

        user_input = st.text_input("Your question:")
        if user_input:
            answer = astra_vector_index.query(user_input, llm=llm).strip()
            st.write(answer)

else:
    st.warning("Please enter the GRoq API Key")




