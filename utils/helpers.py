import streamlit as st

def init_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "documents" not in st.session_state:
        st.session_state.documents = None
    if "api_key_valid" not in st.session_state:
        st.session_state.api_key_valid = False

def display_chat_message(role, content):
    with st.chat_message(role):
        st.markdown(content)
