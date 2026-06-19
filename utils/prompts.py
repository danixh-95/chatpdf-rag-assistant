from langchain_core.prompts import PromptTemplate, ChatPromptTemplate

# Main RAG QA Prompt
QA_PROMPT_TEMPLATE = """You are an expert AI assistant that answers questions based ONLY on the provided context documents.
You must use the context to answer the user's question. 
If the answer is not found in the context, you must EXACTLY state: "I could not find relevant information in the uploaded documents." Do not try to make up an answer.

Always include source citations in your answer. The format should be:

[Your detailed answer here]

Source:
[Source document name]

Relevant Text:
"...[excerpt from document]..."

Context:
{context}

Question:
{question}

Answer:"""

QA_PROMPT = PromptTemplate(
    template=QA_PROMPT_TEMPLATE,
    input_variables=["context", "question"]
)

# Summarization Prompt
SUMMARIZE_PROMPT_TEMPLATE = """You are an expert executive summarizer. Analyze the following document text and provide:
1. Executive Summary (2-3 paragraphs)
2. Key Points (bulleted list)
3. Action Items (if any)
4. Important Facts

Document Text:
{text}

Summary:"""

SUMMARIZE_PROMPT = PromptTemplate(
    template=SUMMARIZE_PROMPT_TEMPLATE,
    input_variables=["text"]
)

# Suggested Questions Prompt
SUGGESTED_QUESTIONS_PROMPT_TEMPLATE = """Based on the following document text, generate 5 to 10 useful, highly relevant questions that a user could ask to understand the document better.
Format the output as a bulleted list of questions.

Document Text:
{text}

Suggested Questions:"""

SUGGESTED_QUESTIONS_PROMPT = PromptTemplate(
    template=SUGGESTED_QUESTIONS_PROMPT_TEMPLATE,
    input_variables=["text"]
)

# Flashcard Generator Prompt
FLASHCARD_PROMPT_TEMPLATE = """Based on the following document text, generate 5 to 10 study flashcards covering the most important concepts.
Format each flashcard exactly as follows:

Question: [The question]
Answer: [The detailed answer]

---

Document Text:
{text}

Flashcards:"""

FLASHCARD_PROMPT = PromptTemplate(
    template=FLASHCARD_PROMPT_TEMPLATE,
    input_variables=["text"]
)

# Quiz Generator Prompt
QUIZ_PROMPT_TEMPLATE = """Based on the following document text, generate a multiple-choice quiz with 5 questions.
Include a mix of difficulty levels.
Format each question exactly as follows:

Question [Number] (Difficulty: [Easy/Medium/Hard]): [The question]
A) [Option A]
B) [Option B]
C) [Option C]
D) [Option D]
Correct Answer: [Letter] - [Explanation]

---

Document Text:
{text}

Quiz:"""

QUIZ_PROMPT = PromptTemplate(
    template=QUIZ_PROMPT_TEMPLATE,
    input_variables=["text"]
)

# Key Insight Extraction Prompt
INSIGHTS_PROMPT_TEMPLATE = """Analyze the following document text and extract the most critical insights. 
Specifically look for and categorize the following (if present):
- Important Dates
- Important Numbers / Financials / Metrics
- Major Decisions
- Risks
- Recommendations

Format the output clearly with headings for each category. If a category is not present in the text, state "None found".

Document Text:
{text}

Key Insights:"""

INSIGHTS_PROMPT = PromptTemplate(
    template=INSIGHTS_PROMPT_TEMPLATE,
    input_variables=["text"]
)
