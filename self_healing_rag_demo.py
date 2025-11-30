"""
The Architecture of Trust: Building a Fully Self-Healing RAG System
Complete Demo Implementation

This demo showcases all components of a self-healing RAG system:
1. Auto-Retrieval: HyDE and Query Decomposition
2. Auto-Ranking & CRAG: Document grading and reranking
3. Auto-Learning: Dynamic prompting and DSPy optimization

Author: Built for educational purposes
Date: November 30, 2025
"""

import os
import json
import asyncio
from typing import List, Dict, Any, Optional
from datetime import datetime

# Import all our components
from hyde import build_hyde_engine, Settings
from query_decomposition import plan_query, SubQueries
from corrective_rag import app as crag_app, GraphState
from reranker import Reranker
from dynamic_prompting import LearningManager

# Core dependencies
from llama_index.core import VectorStoreIndex, Document, SimpleDirectoryReader
from llama_index.llms.openai import OpenAI
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from sentence_transformers import CrossEncoder

class SelfHealingRAGSystem:
    """
    Complete Self-Healing RAG System that combines all components
    """
    
    def __init__(self, openai_api_key: str = None):
        """Initialize the complete RAG system"""
        # Set up API keys
        if openai_api_key:
            os.environ["OPENAI_API_KEY"] = openai_api_key
        
        # Initialize components
        print("🚀 Initializing Self-Healing RAG System...")
        
        # Core LLM
        self.llm = OpenAI(model="gpt-4-turbo", temperature=0.3)
        Settings.llm = self.llm
        
        # Initialize all components
        self.reranker = Reranker()
        self.learning_manager = LearningManager()
        self.vector_index = None
        self.hyde_engine = None
        
        # Demo data
        self.sample_documents = self._create_sample_documents()
        self._setup_vector_index()
        
        # Statistics
        self.query_stats = {
            "total_queries": 0,
            "hyde_used": 0,
            "decomposed_queries": 0,
            "crag_activated": 0,
            "reranked": 0,
            "learning_applied": 0
        }
        
        print("✅ System initialized successfully!")
        
    def _create_sample_documents(self) -> List[Document]:
        """Create sample documents for the demo"""
        sample_texts = [
            """Retrieval-Augmented Generation (RAG) is a technique that combines 
            pre-trained language models with external knowledge retrieval. RAG systems 
            retrieve relevant documents from a knowledge base and use them to generate 
            more accurate and factual responses.""",
            
            """Corrective RAG (CRAG) introduces a self-correction mechanism that grades 
            retrieved documents for relevance. If documents are deemed irrelevant, the 
            system triggers alternative retrieval strategies like web search.""",
            
            """HyDE (Hypothetical Document Embeddings) improves retrieval by generating 
            hypothetical documents that answer the query, then searching for real documents 
            similar to these hypothetical ones.""",
            
            """Cross-encoder reranking provides more accurate document scoring compared 
            to bi-encoder similarity search. It processes query-document pairs together 
            to produce refined relevance scores.""",
            
            """DSPy enables automatic prompt optimization by treating prompts as programs 
            that can be compiled and optimized against specific metrics like accuracy 
            or semantic similarity.""",
            
            """Self-healing RAG systems implement feedback loops that learn from successful 
            query-answer pairs, storing them as examples for future similar queries to 
            improve performance over time.""",
            
            """Query decomposition breaks complex multi-part questions into atomic 
            sub-queries that can be individually processed and then combined for 
            comprehensive answers.""",
            
            """Vector databases enable semantic search by converting documents into 
            high-dimensional embeddings that capture semantic meaning rather than 
            just keyword matches."""
        ]
        
        return [Document(text=text, metadata={"id": i}) for i, text in enumerate(sample_texts)]
    
    def _setup_vector_index(self):
        """Setup the vector index with sample documents"""
        print("📚 Setting up vector index...")
        self.vector_index = VectorStoreIndex.from_documents(self.sample_documents)
        self.hyde_engine = build_hyde_engine(self.vector_index)
        print("✅ Vector index ready!")
    
    def enhanced_retrieve(self, query: str, use_hyde: bool = True, top_k: int = 5) -> List[Document]:
        """Enhanced retrieval with HyDE option"""
        print(f"🔍 Retrieving documents for: '{query}'")
        
        if use_hyde:
            print("  🧠 Using HyDE for enhanced retrieval...")
            response = self.hyde_engine.query(query)
            # Extract documents from HyDE response
            documents = response.source_nodes
            self.query_stats["hyde_used"] += 1
        else:
            print("  📖 Using standard retrieval...")
            retriever = self.vector_index.as_retriever(similarity_top_k=top_k)
            nodes = retriever.retrieve(query)
            documents = nodes
        
        # Convert nodes to Document objects
        docs = []
        for node in documents:
            doc = Document(
                page_content=node.text if hasattr(node, 'text') else str(node),
                metadata=node.metadata if hasattr(node, 'metadata') else {}
            )
            docs.append(doc)
        
        print(f"  ✅ Retrieved {len(docs)} documents")
        return docs
    
    def decompose_and_retrieve(self, query: str) -> tuple[List[str], List[Document]]:
        """Decompose complex queries and retrieve for each sub-query"""
        print(f"🔧 Decomposing query: '{query}'")
        
        try:
            sub_queries = plan_query(query)
            if len(sub_queries) > 1:
                print(f"  📝 Decomposed into {len(sub_queries)} sub-queries:")
                for i, sq in enumerate(sub_queries, 1):
                    print(f"    {i}. {sq}")
                
                # Retrieve for each sub-query
                all_docs = []
                for sq in sub_queries:
                    docs = self.enhanced_retrieve(sq, use_hyde=False, top_k=3)
                    all_docs.extend(docs)
                
                self.query_stats["decomposed_queries"] += 1
                return sub_queries, all_docs
            else:
                print("  ➡️ Query doesn't need decomposition")
                docs = self.enhanced_retrieve(query)
                return [query], docs
        except Exception as e:
            print(f"  ⚠️ Error in decomposition: {e}")
            docs = self.enhanced_retrieve(query)
            return [query], docs
    
    def apply_crag(self, query: str, documents: List[Document]) -> tuple[List[Document], str]:
        """Apply Corrective RAG to filter documents"""
        print("🔍 Applying CRAG (Corrective RAG)...")
        
        try:
            # Prepare state for CRAG
            state = GraphState(
                question=query,
                generation="",
                web_search="No",
                documents=documents
            )
            
            # This would normally run the full CRAG workflow
            # For demo purposes, we'll simulate the grading
            filtered_docs = []
            for doc in documents[:3]:  # Limit for demo
                # Simple relevance check (in reality, this would use the LLM)
                if any(keyword in doc.page_content.lower() for keyword in query.lower().split()):
                    filtered_docs.append(doc)
            
            if len(filtered_docs) < len(documents):
                self.query_stats["crag_activated"] += 1
                print(f"  🚨 CRAG filtered {len(documents) - len(filtered_docs)} irrelevant documents")
            
            return filtered_docs, "Documents filtered by CRAG"
            
        except Exception as e:
            print(f"  ⚠️ Error in CRAG: {e}")
            return documents, "CRAG not applied due to error"
    
    def apply_reranking(self, query: str, documents: List[Document], top_k: int = 3) -> List[Document]:
        """Apply cross-encoder reranking"""
        print("🎯 Applying cross-encoder reranking...")
        
        try:
            # Extract text content for reranking
            doc_texts = [doc.page_content for doc in documents]
            
            if len(doc_texts) > 1:
                reranked_texts = self.reranker.rerank(query, doc_texts, top_k)
                
                # Map back to Document objects
                reranked_docs = []
                for text in reranked_texts:
                    for doc in documents:
                        if doc.page_content == text:
                            reranked_docs.append(doc)
                            break
                
                self.query_stats["reranked"] += 1
                print(f"  ✅ Reranked to top {len(reranked_docs)} documents")
                return reranked_docs
            else:
                print("  ➡️ Not enough documents for reranking")
                return documents
                
        except Exception as e:
            print(f"  ⚠️ Error in reranking: {e}")
            return documents
    
    def apply_dynamic_prompting(self, query: str) -> str:
        """Apply dynamic few-shot learning"""
        print("🧠 Applying dynamic prompting...")
        
        try:
            few_shot_context = self.learning_manager.get_dynamic_prompt(query)
            if few_shot_context:
                self.query_stats["learning_applied"] += 1
                print("  ✅ Applied learned examples from previous successes")
            else:
                print("  ➡️ No relevant past examples found")
            return few_shot_context
        except Exception as e:
            print(f"  ⚠️ Error in dynamic prompting: {e}")
            return ""
    
    def generate_answer(self, query: str, documents: List[Document], few_shot_context: str = "") -> str:
        """Generate final answer using retrieved documents"""
        print("✍️ Generating final answer...")
        
        # Combine document content
        context = "\n\n".join([doc.page_content for doc in documents[:3]])
        
        # Create prompt with optional few-shot examples
        prompt_parts = []
        if few_shot_context:
            prompt_parts.append(few_shot_context)
        
        prompt_parts.extend([
            "Context:",
            context,
            f"\nQuestion: {query}",
            "\nAnswer based on the provided context:"
        ])
        
        prompt = "\n".join(prompt_parts)
        
        try:
            response = self.llm.complete(prompt)
            answer = response.text.strip()
            print("  ✅ Answer generated successfully")
            return answer
        except Exception as e:
            print(f"  ⚠️ Error generating answer: {e}")
            return f"I apologize, but I encountered an error generating an answer: {e}"
    
    def full_pipeline(self, query: str, user_feedback: bool = None, previous_answer: str = None) -> Dict[str, Any]:
        """
        Run the complete self-healing RAG pipeline
        """
        start_time = datetime.now()
        print(f"\n🔄 Starting Self-Healing RAG Pipeline")
        print(f"Query: '{query}'")
        print("=" * 60)
        
        self.query_stats["total_queries"] += 1
        
        # Step 1: Query Enhancement
        sub_queries, documents = self.decompose_and_retrieve(query)
        
        # Step 2: Document Validation (CRAG)
        filtered_docs, crag_status = self.apply_crag(query, documents)
        
        # Step 3: Document Reranking
        reranked_docs = self.apply_reranking(query, filtered_docs)
        
        # Step 4: Dynamic Prompting
        few_shot_context = self.apply_dynamic_prompting(query)
        
        # Step 5: Answer Generation
        answer = self.generate_answer(query, reranked_docs, few_shot_context)
        
        # Step 6: Learning (if feedback provided)
        if user_feedback is True and previous_answer:
            try:
                self.learning_manager.add_good_example(query, previous_answer)
                print("📚 Added successful example to learning system")
            except Exception as e:
                print(f"⚠️ Error adding to learning system: {e}")
        
        end_time = datetime.now()
        processing_time = (end_time - start_time).total_seconds()
        
        result = {
            "query": query,
            "sub_queries": sub_queries,
            "documents_found": len(documents),
            "documents_filtered": len(filtered_docs),
            "final_documents": len(reranked_docs),
            "answer": answer,
            "crag_status": crag_status,
            "processing_time": processing_time,
            "components_used": self._get_components_used()
        }
        
        print("\n" + "=" * 60)
        print(f"✅ Pipeline completed in {processing_time:.2f} seconds")
        print(f"📊 Documents: {len(documents)} → {len(filtered_docs)} → {len(reranked_docs)}")
        
        return result
    
    def _get_components_used(self) -> List[str]:
        """Get list of components used in the last query"""
        components = ["Vector Retrieval"]
        
        if self.query_stats["hyde_used"] > 0:
            components.append("HyDE")
        if self.query_stats["decomposed_queries"] > 0:
            components.append("Query Decomposition")
        if self.query_stats["crag_activated"] > 0:
            components.append("CRAG")
        if self.query_stats["reranked"] > 0:
            components.append("Cross-Encoder Reranking")
        if self.query_stats["learning_applied"] > 0:
            components.append("Dynamic Prompting")
            
        return components
    
    def get_system_stats(self) -> Dict[str, Any]:
        """Get system usage statistics"""
        return {
            "total_queries": self.query_stats["total_queries"],
            "hyde_usage_rate": f"{(self.query_stats['hyde_used'] / max(1, self.query_stats['total_queries']) * 100):.1f}%",
            "decomposition_rate": f"{(self.query_stats['decomposed_queries'] / max(1, self.query_stats['total_queries']) * 100):.1f}%",
            "crag_activation_rate": f"{(self.query_stats['crag_activated'] / max(1, self.query_stats['total_queries']) * 100):.1f}%",
            "reranking_rate": f"{(self.query_stats['reranked'] / max(1, self.query_stats['total_queries']) * 100):.1f}%",
            "learning_rate": f"{(self.query_stats['learning_applied'] / max(1, self.query_stats['total_queries']) * 100):.1f}%",
            "learned_examples": len(self.learning_manager.good_examples)
        }

def demo_interactive_session():
    """Run an interactive demo session"""
    print("""
    🎯 Self-Healing RAG System Demo
    ================================
    
    This system demonstrates:
    • HyDE: Hypothetical Document Embeddings
    • Query Decomposition: Breaking complex queries
    • CRAG: Corrective RAG with document grading
    • Cross-Encoder Reranking: Precision ranking
    • Dynamic Learning: Few-shot from success examples
    
    """)
    
    # Initialize system
    system = SelfHealingRAGSystem()
    
    # Sample queries for demonstration
    demo_queries = [
        "What is RAG and how does it work?",
        "Compare HyDE and standard retrieval methods",
        "How does CRAG improve retrieval quality and what are the benefits of cross-encoder reranking?",
        "Explain the self-correction mechanisms in modern RAG systems",
        "What are the advantages of DSPy optimization for prompts?"
    ]
    
    print("🔥 Running Demo Queries...")
    print("=" * 50)
    
    results = []
    for i, query in enumerate(demo_queries, 1):
        print(f"\n📋 Demo Query {i}/{len(demo_queries)}")
        result = system.full_pipeline(query)
        results.append(result)
        
        print(f"\n💡 Answer:")
        print(f"{result['answer']}")
        print(f"\n📊 Components Used: {', '.join(result['components_used'])}")
        
        # Simulate positive feedback for learning
        if i > 1:  # Add feedback starting from second query
            system.full_pipeline(query, user_feedback=True, previous_answer=result['answer'])
    
    # Show final statistics
    print("\n" + "=" * 60)
    print("📈 SYSTEM PERFORMANCE STATISTICS")
    print("=" * 60)
    stats = system.get_system_stats()
    for key, value in stats.items():
        print(f"{key.replace('_', ' ').title()}: {value}")
    
    return system, results

if __name__ == "__main__":
    # Set your OpenAI API key here or in environment
    # os.environ["OPENAI_API_KEY"] = "your-key-here"
    
    demo_interactive_session()