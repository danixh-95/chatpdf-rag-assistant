import os
import tempfile
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader

def process_uploaded_pdfs(uploaded_files) -> List[Document]:
    """
    Processes a list of Streamlit UploadedFile objects (PDFs)
    and returns a list of LangChain Document objects.
    """
    all_documents = []
    
    for uploaded_file in uploaded_files:
        # Create a temporary file to save the uploaded PDF
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_file_path = tmp_file.name
        
        try:
            # Load the PDF using PyPDFLoader
            loader = PyPDFLoader(tmp_file_path)
            documents = loader.load()
            
            # Add metadata about the source
            for doc in documents:
                doc.metadata["source"] = uploaded_file.name
            
            all_documents.extend(documents)
        finally:
            # Clean up the temporary file
            if os.path.exists(tmp_file_path):
                os.remove(tmp_file_path)
                
    return all_documents
