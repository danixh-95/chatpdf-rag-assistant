import os
import streamlit as st
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import utilities
from utils.helpers import init_session_state, display_chat_message
from utils.pdf_loader import process_uploaded_pdfs
from utils.text_splitter import split_documents
from utils.vector_store import create_vector_store, get_retriever
from utils.rag_chain import get_rag_chain, run_feature_extraction

# Set page configuration
st.set_page_config(
    page_title="ChatPDF RAG Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    /* Add some modern styling here */
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
    }
    .stButton>button {
        border-radius: 20px;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: scale(1.05);
        border-color: #ff4b4b;
    }
    .chat-message {
        padding: 1.5rem; border-radius: 0.5rem; margin-bottom: 1rem; display: flex
    }
    .chat-message.user {
        background-color: #2b313e
    }
    .chat-message.bot {
        background-color: #475063
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
init_session_state()

# Helper to check API Key
def check_api_key():
    api_key = os.getenv("GOOGLE_API_KEY")
    if api_key and api_key != "your_google_api_key_here":
        st.session_state.api_key_valid = True
    else:
        st.session_state.api_key_valid = False

check_api_key()

# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3143/3143460.png", width=50) # Placeholder logo
    st.title("ChatPDF Setup")
    
    if not st.session_state.api_key_valid:
        st.error("⚠️ GOOGLE_API_KEY not found in .env file.")
        st.info("Please add your Gemini API key to the .env file to continue.")
        st.stop()
    else:
        st.success("✅ API Key loaded")
        
    st.divider()
    
    st.subheader("1. Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF files", 
        type="pdf", 
        accept_multiple_files=True,
        help="You can upload multiple PDFs at once."
    )
    
    st.subheader("2. Settings")
    chunk_size = st.slider("Chunk Size", min_value=500, max_value=2000, value=1000, step=100)
    chunk_overlap = st.slider("Chunk Overlap", min_value=0, max_value=500, value=200, step=50)
    temperature = st.slider("AI Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.1)
    retrieval_k = st.slider("Retrieval Count (Top K)", min_value=1, max_value=10, value=5, step=1)
    
    if st.button("Process Documents", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one PDF first.")
        else:
            with st.spinner("Processing PDFs..."):
                try:
                    # 1. Load PDFs
                    documents = process_uploaded_pdfs(uploaded_files)
                    st.session_state.documents = documents
                    
                    # 2. Split into chunks
                    chunks = split_documents(documents, chunk_size, chunk_overlap)
                    
                    # 3. Create Vector Store
                    st.session_state.vector_store = create_vector_store(chunks)
                    
                    st.success(f"Processed {len(uploaded_files)} files into {len(chunks)} chunks!")
                    
                    # Clear chat history on new document upload
                    st.session_state.messages = []
                    
                except Exception as e:
                    st.error(f"Error processing documents: {str(e)}")

    if uploaded_files:
        st.divider()
        st.subheader("Uploaded Files:")
        for file in uploaded_files:
            st.text(f"📄 {file.name}")
            
# ==========================================
# MAIN CONTENT AREA
# ==========================================
st.title("🧠 ChatPDF RAG Assistant")
st.markdown("Ask questions about your uploaded documents or generate insights.")

if not st.session_state.vector_store:
    st.info("👈 Please upload and process PDF documents from the sidebar to start.")
else:
    # Tabs for different features
    tab_chat, tab_summary, tab_insights, tab_flashcards, tab_quiz = st.tabs([
        "💬 Chat", "📑 Summary", "💡 Insights", "📇 Flashcards", "❓ Quiz"
    ])
    
    # ------------------------------------------
    # CHAT TAB
    # ------------------------------------------
    with tab_chat:
        # Display chat messages from history
        for message in st.session_state.messages:
            display_chat_message(message["role"], message["content"])

        # Chat input
        if prompt := st.chat_input("Ask a question about your documents..."):
            # Add user message to chat history
            st.session_state.messages.append({"role": "user", "content": prompt})
            display_chat_message("user", prompt)

            # Generate AI response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        retriever = get_retriever(st.session_state.vector_store, {"k": retrieval_k})
                        rag_chain = get_rag_chain(retriever, temperature=temperature)
                        
                        response = rag_chain.invoke(prompt)
                        st.markdown(response)
                        
                        # Add assistant message to chat history
                        st.session_state.messages.append({"role": "assistant", "content": response})
                    except Exception as e:
                        st.error(f"An error occurred: {str(e)}")

    # Helper function to combine document text for features
    def get_full_document_text():
        if not st.session_state.documents:
            return ""
        # To avoid exceeding token limits, we might want to sample or just use the first few documents
        # For simplicity, joining all text. In a production app, we'd handle token limits here.
        text = "\n\n".join([doc.page_content for doc in st.session_state.documents])
        # Trim if too large for gemini flash context (which is large, but just to be safe)
        return text[:100000]

    # ------------------------------------------
    # SUMMARY TAB
    # ------------------------------------------
    with tab_summary:
        st.subheader("Document Summarization")
        if st.button("Generate Executive Summary"):
            with st.spinner("Analyzing and summarizing..."):
                text = get_full_document_text()
                try:
                    summary = run_feature_extraction(text, "summarize", temperature=temperature)
                    st.markdown(summary)
                except Exception as e:
                    st.error(f"Error generating summary: {str(e)}")

    # ------------------------------------------
    # INSIGHTS TAB
    # ------------------------------------------
    with tab_insights:
        st.subheader("Key Insights Extraction")
        if st.button("Extract Insights"):
            with st.spinner("Extracting insights..."):
                text = get_full_document_text()
                try:
                    insights = run_feature_extraction(text, "insights", temperature=temperature)
                    st.markdown(insights)
                except Exception as e:
                    st.error(f"Error extracting insights: {str(e)}")

    # ------------------------------------------
    # FLASHCARDS TAB
    # ------------------------------------------
    with tab_flashcards:
        st.subheader("Study Flashcards")
        if st.button("Generate Flashcards"):
            with st.spinner("Creating flashcards..."):
                text = get_full_document_text()
                try:
                    flashcards = run_feature_extraction(text, "flashcards", temperature=temperature)
                    st.markdown(flashcards)
                except Exception as e:
                    st.error(f"Error generating flashcards: {str(e)}")

    # ------------------------------------------
    # QUIZ TAB
    # ------------------------------------------
    with tab_quiz:
        st.subheader("Knowledge Quiz")
        if st.button("Generate Quiz"):
            with st.spinner("Creating quiz questions..."):
                text = get_full_document_text()
                try:
                    quiz = run_feature_extraction(text, "quiz", temperature=temperature)
                    st.markdown(quiz)
                except Exception as e:
                    st.error(f"Error generating quiz: {str(e)}")

