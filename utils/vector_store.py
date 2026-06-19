from typing import List
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from utils.embeddings import get_embeddings

def create_vector_store(chunks: List[Document]) -> FAISS:
    """
    Creates a FAISS vector store from a list of document chunks.
    """
    embeddings = get_embeddings()
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store

def get_retriever(vector_store: FAISS, search_kwargs: dict = None):
    """
    Returns a retriever from the vector store.
    """
    if search_kwargs is None:
        search_kwargs = {"k": 5}
    return vector_store.as_retriever(search_kwargs=search_kwargs)
