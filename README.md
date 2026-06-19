# ChatPDF RAG Assistant

A production-ready AI web application that enables users to upload PDF documents and interact with them using a state-of-the-art Retrieval-Augmented Generation (RAG) pipeline.

Powered by **Streamlit**, **Google Gemini 2.5 Flash**, **LangChain**, and **FAISS**.

---

## 🌟 Features

- **Multi-PDF Upload**: Upload one or multiple large PDF documents simultaneously.
- **RAG-Powered Chat**: Ask natural language questions; answers are grounded strictly in the uploaded documents.
- **Source Citations**: Every answer includes the exact source document name and the relevant excerpt.
- **AI Document Summarization**: Instantly generate an executive summary, key points, and action items.
- **Study Flashcards**: Automatically generate Q&A flashcards based on document content.
- **Knowledge Quiz Generation**: Create multiple-choice quizzes with varying difficulty levels to test comprehension.
- **Key Insight Extraction**: Automatically identify important dates, financial metrics, risks, and recommendations.
- **Customizable Settings**: Tweak chunk size, overlap, AI temperature, and retrieval context count via the sidebar.

---

## 🏗️ Architecture

```mermaid
graph TD
    A[User] -->|Upload PDFs| B(Streamlit UI)
    B --> C[PyPDFLoader]
    C -->|Extract Text| D[RecursiveCharacterTextSplitter]
    D -->|Chunks| E[GoogleGenerativeAIEmbeddings]
    E -->|Vectors| F[(FAISS Vector Database)]
    
    A -->|Ask Question| B
    B --> G[LangChain RAG Pipeline]
    G -->|Embed Query| E
    E -->|Search| F
    F -->|Top-K Context| G
    G -->|Context + Query| H[Gemini 2.5 Flash LLM]
    H -->|Answer with Citations| B
```

---

## 🚀 Installation & Setup

1. **Clone the repository** (if applicable) or navigate to the project directory:
   ```bash
   cd ChatPDF
   ```

2. **Create a virtual environment (Optional but recommended)**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables**:
   Create a `.env` file in the root directory (you can copy `.env.example`) and add your Google Gemini API key:
   ```
   GOOGLE_API_KEY="your_google_api_key_here"
   ```

---

## 💡 Usage

Run the Streamlit application locally:

```bash
streamlit run app.py
```

1. Open your browser to the URL provided by Streamlit (usually `http://localhost:8501`).
2. Upload your PDF(s) in the sidebar.
3. Click **"Process Documents"**.
4. Use the main interface to Chat, view Summaries, extract Insights, or generate Quizzes and Flashcards.

---

## 🛠️ Technology Stack & ATS Keywords

- **Artificial Intelligence** & **Generative AI**
- **Large Language Models (LLMs)** (Google Gemini)
- **Retrieval Augmented Generation (RAG)**
- **Vector Databases** (FAISS)
- **Natural Language Processing (NLP)** & **Semantic Search**
- **Prompt Engineering**
- **Python**, **LangChain**, **Streamlit**

---

## 🔮 Future Improvements

- Streaming responses for faster perceived generation times.
- Export chat logs to PDF or Markdown.
- Multi-session chat history storage.
- Optical Character Recognition (OCR) support for scanned PDFs.
- Voice-to-text input for questions.
