import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings

def get_embeddings():
    """
    Returns the Google Generative AI Embeddings instance.
    """
    # Ensure the API key is available
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY environment variable is not set.")
        
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-2",
        google_api_key=api_key
    )
