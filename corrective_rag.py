from typing import List, TypedDict
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph, START

# --- 1. Define State ---
class GraphState(TypedDict):
    question: str
    generation: str
    web_search: str # 'Yes' or 'No' flag
    documents: List

# --- 2. Initialize Components ---
grader_llm = ChatOpenAI(model="gpt-4-turbo", temperature=0)
generator_llm = ChatOpenAI(model="gpt-4-turbo", temperature=0)
web_tool = TavilySearchResults(k=3)

# --- 3. Define Nodes ---

def grade_documents(state):
    """
    The 'Self-Healing' Node: Filters out bad documents.
    """
    print("---CHECK RELEVANCE---")
    question = state["question"]
    documents = state["documents"]
    
    # Structured output for binary grading
    structured_llm = grader_llm.with_structured_output(dict)
    
    prompt = PromptTemplate(
        template="""You are a grader assessing relevance. 
        Doc: {context} 
        Question: {question}
        Return JSON with key 'score' as 'yes' or 'no'.""",
        input_variables=["context", "question"],
    )
    chain = prompt | structured_llm
    
    filtered_docs = []
    web_search = "No"
    
    for d in documents:
        grade = chain.invoke({"question": question, "context": d.page_content})
        if grade.get('score') == 'yes':
            filtered_docs.append(d)
        else:
            # If we lose context, we trigger the fallback
            web_search = "Yes"
            
    return {"documents": filtered_docs, "question": question, "web_search": web_search}

def transform_query(state):
    """
    Self-Correction: Rewrite the query for better web search results.
    """
    print("---TRANSFORM QUERY---")
    question = state["question"]
    # Simple re-writer chain
    prompt = PromptTemplate(template="Rewrite this for web search: {question}", input_variables=["question"])
    chain = prompt | generator_llm
    better_q = chain.invoke({"question": question}).content
    return {"question": better_q}

def web_search_node(state):
    print("---WEB SEARCH---")
    docs = web_tool.invoke({"query": state["question"]})
    # Append web results to existing documents
    web_results = [Document(page_content=d["content"]) for d in docs]
    return {"documents": state["documents"] + web_results}

def generate(state):
    print("---GENERATE---")
    # Standard RAG generation chain here
    # generation = rag_chain.invoke(...)
    return {"generation": "Final Answer Placeholder"}

# --- 4. Build Graph ---
workflow = StateGraph(GraphState)

# Add Nodes
workflow.add_node("retrieve", lambda x: {"documents": []})  # Placeholder for retrieval
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("transform_query", transform_query)
workflow.add_node("web_search_node", web_search_node)
workflow.add_node("generate", generate)

# Add Edges
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_documents")

def decide_to_generate(state):
    if state["web_search"] == "Yes":
        return "transform_query"
    return "generate"

workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {"transform_query": "transform_query", "generate": "generate"}
)
workflow.add_edge("transform_query", "web_search_node")
workflow.add_edge("web_search_node", "generate")
workflow.add_edge("generate", END)

app = workflow.compile()
