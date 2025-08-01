import streamlit as st
import asyncio
import os
import tempfile
from langchain.schema import Document
from unstructured.partition.auto import partition
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.prompts import ChatPromptTemplate 
from langchain.chains.combine_documents import create_stuff_documents_chain

try:
    asyncio.get_running_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

# UI Elements
st.title("QA based on uploaded pdf")
uploaded_file = st.file_uploader("Upload your PDF file", type=["pdf"])
user_query = st.text_input("Ask a question about your resume:")

# Enter your API key in a secure Streamlit text input
api_key = st.text_input("Enter your Google API key", type="password")
if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key

# Process only if a file and query are provided
if uploaded_file and user_query and api_key:
    # Save file to temp location
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        temp_file_path = tmp_file.name

    # Partition document
    with st.spinner("Parsing document..."):
        elements = partition(filename=temp_file_path, content_type="application/pdf")

    # Convert to full text
    text = ""
    for el in elements:
        text += str(el)

    # Text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        separators=['\n\n', '\n', '.', ','],
        chunk_size=300
    )
    chunks = text_splitter.split_text(text)

    # Embedding & vector DB
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vector_store = FAISS.from_texts(chunks, embeddings)

    # Perform semantic search
    matching_chunks = vector_store.similarity_search(user_query)

    # LLM chain setup
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
        max_tokens=None,
        timeout=None,
        max_retries=2,
    )
    customized_prompt = ChatPromptTemplate.from_template("""
    You are my assistant tutor. Answer the question based on the following context and if you did not get the context simply say
    "I don't know Achal" : {context} Question: {input} 
    """)
    chain = create_stuff_documents_chain(llm, customized_prompt)

    # Run the chain
    with st.spinner("Thinking..."):
        output = chain.invoke({"input": user_query, "context": matching_chunks})

    # Show the result
    st.subheader("Answer:")
    st.write(output)
