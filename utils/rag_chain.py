import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from utils.prompts import (
    QA_PROMPT, 
    SUMMARIZE_PROMPT, 
    SUGGESTED_QUESTIONS_PROMPT, 
    FLASHCARD_PROMPT, 
    QUIZ_PROMPT, 
    INSIGHTS_PROMPT
)

def get_llm(temperature=0.2, max_tokens=1024):
    """Returns the Gemini LLM instance."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY environment variable is not set.")
        
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=temperature,
        max_output_tokens=max_tokens,
        google_api_key=api_key
    )

def format_docs(docs):
    """Format documents for the context window, including source metadata."""
    formatted_docs = []
    for d in docs:
        source = d.metadata.get("source", "Unknown")
        content = d.page_content.replace("\n", " ")
        formatted_docs.append(f"Source: {source}\nContent: {content}")
    return "\n\n".join(formatted_docs)

def get_rag_chain(retriever, temperature=0.2, max_tokens=1024):
    """Builds and returns the RAG pipeline."""
    llm = get_llm(temperature, max_tokens)
    
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | QA_PROMPT
        | llm
        | StrOutputParser()
    )
    
    return rag_chain

def run_feature_extraction(text: str, feature_type: str, temperature=0.3):
    """Runs a specific AI feature (summarize, quiz, etc.) on the provided text."""
    llm = get_llm(temperature=temperature)
    
    prompts = {
        "summarize": SUMMARIZE_PROMPT,
        "questions": SUGGESTED_QUESTIONS_PROMPT,
        "flashcards": FLASHCARD_PROMPT,
        "quiz": QUIZ_PROMPT,
        "insights": INSIGHTS_PROMPT
    }
    
    if feature_type not in prompts:
        raise ValueError(f"Unknown feature type: {feature_type}")
        
    prompt = prompts[feature_type]
    
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"text": text})
