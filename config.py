# Configuration file for Self-Healing RAG System
# Set your API keys and model preferences here

import os

# OpenAI Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-openai-api-key-here")
OPENAI_MODEL = "gpt-4-turbo"
OPENAI_TEMPERATURE = 0.3

# Tavily Search Configuration (for CRAG web search)
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "your-tavily-api-key-here")

# Model Configurations
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
EMBEDDING_MODEL = "text-embedding-ada-002"

# System Parameters
DEFAULT_TOP_K = 5
RERANK_TOP_K = 3
MAX_CONTEXT_LENGTH = 4000
SIMILARITY_THRESHOLD = 0.7

# Demo Configuration
ENABLE_WEB_SEARCH = False  # Set to True if you have Tavily API key
VERBOSE_OUTPUT = True
SAVE_RESULTS = True
RESULTS_FILE = "rag_demo_results.json"

# Prompt Templates
HYDE_PROMPT_TEMPLATE = """
Write a detailed passage that answers the following question: {query}

Make the passage informative and comprehensive, as if it were from a high-quality document.
"""

CRAG_GRADER_PROMPT = """
You are a grader assessing the relevance of a retrieved document to a user question.

Retrieved document: 
{context}

User question: 
{question}

If the document contains information that helps answer the question, grade it as relevant.
If the document does not contain helpful information, grade it as not relevant.

Return only a JSON with a single key 'score' and value 'yes' for relevant or 'no' for not relevant.
"""

QUERY_REWRITE_PROMPT = """
You are an expert at rewriting queries for better web search results.

Original query: {query}

Rewrite this query to be more specific and search-friendly while maintaining the same intent.
Return only the rewritten query.
"""

ANSWER_GENERATION_PROMPT = """
{few_shot_examples}

Based on the following context, answer the user's question accurately and concisely.

Context:
{context}

Question: {question}

Answer:
"""