import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(page_title="RAG Assistant", page_icon="🤖")
st.title("RAG Assistant")
st.caption("Powered by LangChain + PostgreSQL (pgvector) + OpenAI")

with st.sidebar:
    st.header("Add Documents")
    doc_input = st.text_area("Enter documents (one per line)")
    if st.button("Upload Documents"):
        if doc_input.strip():
            texts = [t.strip() for t in doc_input.strip().split("\n") if t.strip()]
            response = requests.post(f"{API_URL}/documents", json={"texts": texts})
            if response.ok:
                st.success(response.json()["message"])
            else:
                st.error("Failed to upload documents.")
        else:
            st.warning("Please enter at least one document.")

st.header("Ask a Question")
question = st.text_input("Your question")
if st.button("Ask"):
    if question.strip():
        with st.spinner("Thinking..."):
            response = requests.post(f"{API_URL}/query", json={"question": question})
            if response.ok:
                st.success(response.json()["answer"])
            else:
                st.error("Failed to get an answer.")
    else:
        st.warning("Please enter a question.")
