from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from typing import List

# Define the output schema
class SubQueries(BaseModel):
    """The set of sub-questions to retrieve."""
    questions: List[str] = Field(description="List of atomic sub-questions.")

# Setup the planner LLM
llm = ChatOpenAI(model="gpt-4-turbo", temperature=0)

system_prompt = """You are an expert researcher. Break down the user's complex query. 
into simple, atomic sub-queries that a search engine can answer."""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{query}")
])

# Create the chain
planner = prompt | llm.with_structured_output(SubQueries)

def plan_query(query: str):
    result = planner.invoke({"query": query})
    return result.questions

# Usage
# sub_qs = plan_query("Compare Llama-3 and GPT-4 on coding benchmarks")
# print(sub_qs) 
# Output:
