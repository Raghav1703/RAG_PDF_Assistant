import os
import streamlit as st
from ingest import load_and_split_pdf
from rag_pipeline import create_vectorstore, load_qa_chain

st.set_page_config(page_title="RAG PDF Assistant", layout="centered")

st.title("RAG-Based Intelligent Document Assistant")

# -------- Session state --------
if "vector_ready" not in st.session_state:
    st.session_state.vector_ready = False

if "messages" not in st.session_state:
    st.session_state.messages = []

# -------- PDF Upload --------
st.subheader("Upload PDF Documents")

uploaded_files = st.file_uploader(
    "Upload one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    if st.button("Process Documents"):
        with st.spinner("Processing documents..."):
            all_chunks = []

            os.makedirs("data/pdfs", exist_ok=True)

            for uploaded_file in uploaded_files:
                file_path = os.path.join("data/pdfs", uploaded_file.name)

                with open(file_path, "wb") as f:
                    f.write(uploaded_file.read())

                chunks = load_and_split_pdf(file_path)
                all_chunks.extend(chunks)

            create_vectorstore(all_chunks)
            st.session_state.vector_ready = True
            st.success("Documents processed successfully!")

# -------- Load RAG Chain --------
@st.cache_resource
def load_chain():
    return load_qa_chain()

if st.session_state.vector_ready:
    qa = load_chain()

    st.divider()
    st.subheader("Ask Questions")

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_query = st.chat_input("Ask a question from the uploaded documents")

    if user_query:
        # User message
        st.session_state.messages.append(
            {"role": "user", "content": user_query}
        )
        with st.chat_message("user"):
            st.markdown(user_query)

        # Assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = qa.invoke(user_query)
                st.markdown(response)

        st.session_state.messages.append(
            {"role": "assistant", "content": response}
        )
else:
    st.info("Please upload and process PDF documents to start asking questions.")
