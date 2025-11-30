# Sample data and documents for the Self-Healing RAG Demo

from llama_index.core import Document
from typing import List, Dict, Any

def get_sample_documents() -> List[Document]:
    """
    Return a comprehensive set of sample documents about RAG systems
    for demonstration purposes.
    """
    
    documents_data = [
        {
            "title": "Introduction to Retrieval-Augmented Generation",
            "content": """Retrieval-Augmented Generation (RAG) is a machine learning technique that combines 
            the power of large language models with external knowledge retrieval systems. RAG architectures 
            consist of two main components: a retriever that finds relevant documents from a knowledge base, 
            and a generator that uses these documents to produce accurate responses. This approach addresses 
            the knowledge cutoff problem in language models and reduces hallucinations by grounding responses 
            in factual information. RAG systems are particularly useful for question-answering, document 
            summarization, and knowledge-intensive tasks where up-to-date or domain-specific information is required.""",
            "category": "basic_concepts",
            "difficulty": "beginner"
        },
        {
            "title": "Hypothetical Document Embeddings (HyDE)",
            "content": """HyDE (Hypothetical Document Embeddings) is an advanced retrieval technique that addresses 
            the asymmetry between queries and documents in vector search. Traditional retrieval methods often fail 
            because short queries don't match well with longer document passages. HyDE solves this by first using 
            an LLM to generate a hypothetical document that would answer the query, then searching for real documents 
            similar to this hypothetical one. This approach leverages the LLM's knowledge to bridge the gap between 
            query and document representations, leading to more relevant retrieval results. Studies show HyDE can 
            improve retrieval accuracy by 20-30% compared to standard semantic search methods.""",
            "category": "retrieval_enhancement",
            "difficulty": "intermediate"
        },
        {
            "title": "Corrective RAG (CRAG) Architecture",
            "content": """Corrective RAG (CRAG) introduces a self-healing mechanism to traditional RAG systems by 
            adding a critical evaluation step. After document retrieval, CRAG employs a grader model to assess 
            the relevance and quality of retrieved documents. If documents are deemed insufficient or irrelevant, 
            the system triggers corrective actions such as query reformulation or alternative search strategies 
            like web search. This approach prevents the generation of answers based on poor or irrelevant context, 
            significantly reducing hallucination rates. CRAG systems show improved accuracy and reliability, 
            particularly in scenarios where the knowledge base may not contain relevant information.""",
            "category": "self_healing",
            "difficulty": "advanced"
        },
        {
            "title": "Cross-Encoder Reranking for Precision",
            "content": """Cross-encoder reranking is a two-stage approach that significantly improves retrieval 
            precision in RAG systems. While bi-encoders (used in initial retrieval) encode queries and documents 
            separately, cross-encoders process query-document pairs jointly, allowing for more nuanced relevance 
            scoring. The typical workflow involves: 1) Initial retrieval of top-k documents using fast bi-encoders, 
            2) Reranking these candidates using slower but more accurate cross-encoders. Models like MS MARCO 
            cross-encoders can improve precision by 15-25% while maintaining reasonable latency. This technique 
            is especially valuable for complex queries where subtle semantic relationships matter.""",
            "category": "ranking_optimization",
            "difficulty": "intermediate"
        },
        {
            "title": "Query Decomposition Strategies",
            "content": """Query decomposition is a preprocessing technique that breaks complex, multi-faceted queries 
            into simpler atomic sub-queries. This approach is particularly effective for comparative questions, 
            multi-step reasoning tasks, and queries that require information from multiple sources. Modern 
            decomposition methods use LLMs to analyze query structure and identify independent sub-components. 
            Each sub-query is then processed separately through the RAG pipeline, and results are combined to 
            form a comprehensive answer. This technique improves coverage and reduces the likelihood of missing 
            relevant information due to retrieval limitations with complex queries.""",
            "category": "query_processing",
            "difficulty": "intermediate"
        },
        {
            "title": "Dynamic Few-Shot Learning in RAG",
            "content": """Dynamic few-shot learning enables RAG systems to learn from successful interactions 
            and improve over time. When a query-answer pair receives positive user feedback, it's stored in 
            a specialized knowledge base. For future queries, the system retrieves similar successful examples 
            and includes them in the prompt as few-shot demonstrations. This approach creates a feedback loop 
            where the system continuously improves its response quality based on real user interactions. 
            Dynamic prompting can improve answer quality by 10-20% and helps maintain consistency in response 
            style and format across similar queries.""",
            "category": "learning_systems",
            "difficulty": "advanced"
        },
        {
            "title": "DSPy Framework for RAG Optimization",
            "content": """DSPy (Declarative Self-improving Language Programs) represents a paradigm shift in 
            prompt engineering by treating prompts as programs that can be automatically optimized. Instead 
            of manual prompt crafting, DSPy allows developers to define program signatures and optimization 
            metrics, then automatically compiles optimized prompts through techniques like MIPROv2. For RAG 
            systems, DSPy can optimize retrieval queries, grading prompts, and generation templates 
            simultaneously. The framework supports various optimization algorithms and can adapt to different 
            datasets and evaluation metrics, making it particularly valuable for production RAG deployments.""",
            "category": "optimization_frameworks",
            "difficulty": "advanced"
        },
        {
            "title": "Vector Database Fundamentals",
            "content": """Vector databases form the foundation of modern RAG systems by enabling semantic search 
            over large document collections. These specialized databases store high-dimensional embeddings 
            generated from text documents and support efficient similarity search operations. Key features include 
            approximate nearest neighbor (ANN) search algorithms, horizontal scalability, and real-time indexing 
            capabilities. Popular vector databases like Pinecone, Weaviate, and Chroma each offer different 
            trade-offs between speed, accuracy, and scalability. Understanding vector database characteristics 
            is crucial for optimizing RAG performance and handling large-scale document collections.""",
            "category": "infrastructure",
            "difficulty": "intermediate"
        },
        {
            "title": "Evaluation Metrics for RAG Systems",
            "content": """Evaluating RAG systems requires a multi-faceted approach that considers both retrieval 
            and generation quality. Key metrics include retrieval precision and recall, answer accuracy, 
            faithfulness to source documents, and latency. RAGAS (RAG Assessment) provides a comprehensive 
            framework with metrics like context relevance, answer relevance, and faithfulness scores. For 
            production systems, it's important to track user satisfaction metrics, error rates, and system 
            reliability. Automated evaluation using LLM-as-a-judge approaches can provide scalable assessment, 
            while human evaluation remains important for nuanced quality judgments.""",
            "category": "evaluation",
            "difficulty": "intermediate"
        },
        {
            "title": "Production Deployment Considerations",
            "content": """Deploying RAG systems in production requires careful consideration of scalability, 
            latency, and reliability factors. Key architectural decisions include choosing between cloud and 
            on-premise deployment, implementing caching strategies, and designing fault-tolerant pipelines. 
            Monitoring and observability are crucial for tracking system performance and identifying bottlenecks. 
            Security considerations include data privacy, access control, and protecting against prompt injection 
            attacks. Cost optimization strategies involve balancing model quality with computational resources, 
            implementing efficient batch processing, and using appropriate hardware accelerators for vector 
            operations.""",
            "category": "production",
            "difficulty": "advanced"
        }
    ]
    
    documents = []
    for i, doc_data in enumerate(documents_data):
        doc = Document(
            text=doc_data["content"],
            metadata={
                "id": i,
                "title": doc_data["title"],
                "category": doc_data["category"],
                "difficulty": doc_data["difficulty"]
            }
        )
        documents.append(doc)
    
    return documents

def get_sample_queries() -> List[Dict[str, Any]]:
    """
    Return sample queries with metadata for testing different system components
    """
    
    queries = [
        {
            "query": "What is RAG and how does it work?",
            "complexity": "simple",
            "expected_components": ["basic_retrieval"],
            "description": "Basic question testing fundamental retrieval and generation"
        },
        {
            "query": "How does HyDE improve retrieval compared to standard semantic search?",
            "complexity": "medium", 
            "expected_components": ["hyde", "comparison"],
            "description": "Tests HyDE understanding and comparative reasoning"
        },
        {
            "query": "Compare the benefits of cross-encoder reranking versus bi-encoder similarity search, and explain when each approach is most effective",
            "complexity": "complex",
            "expected_components": ["query_decomposition", "reranking", "crag"],
            "description": "Complex comparative query testing decomposition and multi-step reasoning"
        },
        {
            "query": "What are the main advantages of CRAG over traditional RAG systems?",
            "complexity": "medium",
            "expected_components": ["crag", "comparison"],
            "description": "Tests understanding of self-healing mechanisms"
        },
        {
            "query": "How do vector databases enable semantic search and what are the key considerations for production deployment?",
            "complexity": "complex",
            "expected_components": ["query_decomposition", "multiple_domains"],
            "description": "Multi-domain query spanning infrastructure and deployment"
        },
        {
            "query": "Explain the DSPy optimization framework for RAG systems",
            "complexity": "medium",
            "expected_components": ["optimization", "frameworks"],
            "description": "Tests understanding of advanced optimization techniques"
        },
        {
            "query": "What evaluation metrics should be used for RAG systems and how can they be measured?",
            "complexity": "medium",
            "expected_components": ["evaluation", "metrics"],
            "description": "Tests knowledge of evaluation and measurement approaches"
        },
        {
            "query": "How does dynamic few-shot learning work in RAG and what are its benefits?",
            "complexity": "medium",
            "expected_components": ["learning_systems", "adaptation"],
            "description": "Tests understanding of learning and adaptation mechanisms"
        }
    ]
    
    return queries

def get_feedback_examples() -> List[Dict[str, str]]:
    """
    Return example successful query-answer pairs for dynamic learning
    """
    
    examples = [
        {
            "query": "What is the main advantage of RAG systems?",
            "answer": "The main advantage of RAG systems is that they combine the generation capabilities of large language models with external knowledge retrieval, allowing them to provide factual, up-to-date information while reducing hallucinations."
        },
        {
            "query": "How does HyDE work?", 
            "answer": "HyDE works by first using an LLM to generate a hypothetical document that would answer the query, then searching for real documents similar to this hypothetical one, bridging the gap between query and document representations."
        },
        {
            "query": "What is CRAG?",
            "answer": "CRAG (Corrective RAG) is a self-healing mechanism that adds a grader model to assess retrieved documents' relevance and triggers corrective actions like query reformulation if documents are insufficient."
        }
    ]
    
    return examples