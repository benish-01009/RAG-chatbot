import streamlit as st
from chat import answer

st.set_page_config(page_title="RAG Chatbot", page_icon="💬")
st.title("💬 Chat with your documents")
st.caption("Ask questions about the PDFs in your data folder.")

# Keep the conversation between interactions
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input box
question = st.chat_input("Ask a question about your documents...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching your documents..."):
            text, sources = answer(question)
        st.markdown(text)
        st.caption("Sources: " + ", ".join(sources))

    st.session_state.messages.append(
        {"role": "assistant", "content": f"{text}\n\n*Sources: {', '.join(sources)}*"}
    )