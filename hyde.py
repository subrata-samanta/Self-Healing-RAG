from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.core.indices.query.query_transform import HyDEQueryTransform
from llama_index.core.query_engine import TransformQueryEngine
from llama_index.llms.openai import OpenAI

# 1. Configure the LLM for hallucination
Settings.llm = OpenAI(model="gpt-4-turbo", temperature=0.7)

def build_hyde_engine(index):
    # Initialize HyDE transformation
    # include_original=True ensures we search for BOTH the query and the hallucination
    hyde = HyDEQueryTransform(include_original=True)
    
    # Create a standard retriever engine
    base_query_engine = index.as_query_engine(similarity_top_k=5)
    
    # Wrap it with the TransformQueryEngine
    # This middleware intercepts the query, generates the hypothetical doc, and executes the search
    hyde_engine = TransformQueryEngine(base_query_engine, query_transform=hyde)
    
    return hyde_engine

# Usage
# index = VectorStoreIndex.from_documents(docs)
# engine = build_hyde_engine(index)
# response = engine.query("Explain the self-correction mechanism in CRAG")
