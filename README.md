# Self-healing RAG: corrective RAG with HyDE, reranking and web fallback

A Python implementation of a retrieval-augmented generation (RAG) pipeline that catches its own mistakes. It rewrites weak queries with HyDE and query decomposition, grades the retrieved documents, falls back to web search when they aren't good enough (corrective RAG, or CRAG), reranks with a cross-encoder, and reuses past successful answers as few-shot examples. Built with LangGraph, DSPy and OpenAI models.

The article behind this repo: [Building a fully self-healing RAG system](https://pub.towardsai.net/building-a-fully-self-healing-rag-system-ec21b2028809) (Towards AI).

## 🎯 System Overview

Traditional RAG systems are fragile. They assume every step works perfectly, and when one component fails, the error propagates silently to the user. This self-healing RAG system implements **closed-loop architecture** with three key layers:

1. **Auto-Retrieval**: Fixing user queries before they hit the database
2. **Auto-Ranking & CRAG**: Validating and filtering retrieved data  
3. **Auto-Learning**: Optimizing the system over time using feedback

## 🔧 Core Components

### 1. Auto-Retrieval (Input Layer)
- **HyDE (Hypothetical Document Embeddings)**: Generates hypothetical documents to improve retrieval accuracy
- **Query Decomposition**: Breaks complex multi-part questions into atomic sub-queries

### 2. Corrective RAG (Control Layer)  
- **Document Grading**: LLM evaluates retrieved documents for relevance
- **Fallback Mechanisms**: Triggers web search when local documents are insufficient
- **Self-Correction**: Rewrites queries for better search results

### 3. Auto-Ranking (Precision Layer)
- **Cross-Encoder Reranking**: Bi-encoder → Cross-encoder pipeline for precise scoring
- **Two-stage retrieval**: Fast initial search + accurate final ranking

### 4. Auto-Learning (Evolution Layer)
- **Dynamic Few-Shot Learning**: Learns from successful query-answer pairs
- **Feedback Loops**: Stores and retrieves examples from past successes
- **DSPy Integration**: Automated prompt optimization

## 📁 Repository Structure

```
self_rag/
├── hyde.py                      # HyDE implementation
├── query_decomposition.py       # Query decomposition logic  
├── corrective_rag.py           # CRAG workflow with LangGraph
├── reranker.py                 # Cross-encoder reranking
├── dynamic_prompting.py        # Learning system
├── dspy_optimization.py        # DSPy framework integration
├── self_healing_rag_demo.py    # Main orchestrator system
├── interactive_demo.py         # Interactive CLI interface
├── config.py                   # Configuration settings
├── sample_data.py             # Sample documents and queries
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## 🚀 Quick Start

### 1. Installation

```bash
git clone https://github.com/subrata-samanta/Self-Healing-RAG.git
cd Self-Healing-RAG

# Create virtual environment (recommended)
python -m venv rag_env
source rag_env/bin/activate  # On Windows: rag_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

Set your OpenAI API key:

```bash
# Option 1: Environment variable
export OPENAI_API_KEY="your-openai-api-key-here"

# Option 2: Edit config.py
# Update OPENAI_API_KEY in config.py
```

Optional: Set up Tavily API for web search functionality:
```bash
export TAVILY_API_KEY="your-tavily-api-key-here"
```

### 3. Run the Demo

**Interactive Mode (Recommended):**
```bash
python interactive_demo.py
```

**Direct Demo:**
```bash
python self_healing_rag_demo.py
```

**Quick Demo:**
```bash
python quick_demo.py
```

## 💡 Usage Examples

### Basic Query Processing
```python
from self_healing_rag_demo import SelfHealingRAGSystem

# Initialize system
system = SelfHealingRAGSystem(openai_api_key="your-key")

# Process a query
result = system.full_pipeline("What is RAG and how does it work?")

print(f"Answer: {result['answer']}")
print(f"Components used: {result['components_used']}")
print(f"Processing time: {result['processing_time']:.2f}s")
```

### Component Testing
```python
# Test individual components
query = "Compare HyDE vs standard retrieval"

# 1. Test HyDE vs standard retrieval
standard_docs = system.enhanced_retrieve(query, use_hyde=False)
hyde_docs = system.enhanced_retrieve(query, use_hyde=True)

# 2. Test query decomposition  
from query_decomposition import plan_query
sub_queries = plan_query("How does CRAG work and what are its benefits?")

# 3. Test document reranking
docs = system.enhanced_retrieve(query)
reranked = system.apply_reranking(query, docs, top_k=3)

# 4. Test learning system
system.learning_manager.add_good_example(query, "Great answer here")
context = system.apply_dynamic_prompting("Similar query")
```

### Advanced Pipeline Customization
```python
# Custom pipeline with specific components
def custom_pipeline(system, query):
    # Step 1: Enhanced retrieval with HyDE
    docs = system.enhanced_retrieve(query, use_hyde=True)
    
    # Step 2: Apply CRAG filtering  
    filtered_docs, status = system.apply_crag(query, docs)
    
    # Step 3: Rerank for precision
    final_docs = system.apply_reranking(query, filtered_docs)
    
    # Step 4: Generate with dynamic prompting
    few_shot = system.apply_dynamic_prompting(query)
    answer = system.generate_answer(query, final_docs, few_shot)
    
    return {
        "answer": answer,
        "documents_used": len(final_docs),
        "crag_status": status
    }
```

## 🧪 Interactive Demo Features

The interactive demo (`interactive_demo.py`) provides:

### 1. **Custom Query Mode**
- Enter any question about RAG systems
- See real-time component activation
- Provide feedback for learning

### 2. **Sample Query Testing**  
- Pre-built queries of varying complexity
- Batch processing capabilities
- Performance comparison

### 3. **Component Testing**
- Individual component analysis
- A/B testing (e.g., HyDE vs standard)
- Performance metrics

### 4. **System Analytics**
- Usage statistics
- Component activation rates  
- Performance monitoring
- Session result export

## 📊 Sample Queries

Try these queries to see different components in action:

**Basic (Standard Retrieval):**
- "What is RAG?"
- "How does vector search work?"

**Intermediate (HyDE + Reranking):**
- "What are the benefits of HyDE over standard retrieval?"
- "How does cross-encoder reranking improve precision?"

**Complex (Full Pipeline):**
- "Compare the advantages of CRAG versus traditional RAG systems and explain when each approach is most effective"
- "How do vector databases enable semantic search and what are the key considerations for production deployment?"

## 🔬 Technical Architecture

### System Flow
```
User Query
    ↓
[Query Enhancement]
    ├── HyDE Generation
    └── Query Decomposition  
    ↓
[Document Retrieval]
    ├── Vector Search
    └── Multiple Sub-queries
    ↓
[Document Validation]
    ├── CRAG Grader
    ├── Relevance Filtering
    └── Web Search Fallback
    ↓
[Precision Ranking]
    ├── Cross-Encoder Scoring
    └── Top-K Selection
    ↓
[Dynamic Learning]
    ├── Few-Shot Examples
    └── Success Pattern Recognition
    ↓
[Answer Generation]
    ├── Context Assembly
    └── LLM Generation
    ↓
Final Answer + Metadata
```

### Key Algorithms

1. **HyDE Algorithm**:
   ```
   query → LLM(generate hypothetical doc) → embed(hypothetical) → search(similar real docs)
   ```

2. **CRAG Workflow**:
   ```  
   docs → LLM(grade relevance) → filter → if(insufficient) → web_search → combine
   ```

3. **Two-Stage Ranking**:
   ```
   query → bi-encoder(top-50) → cross-encoder(top-5) → final_docs
   ```

4. **Dynamic Learning**:
   ```
   feedback(+) → store(query, answer) → future_query → retrieve(similar examples) → few_shot_prompt
   ```

## 🛠️ Customization

### Adding New Components

1. **Create your component module:**
```python
# my_component.py
class MyRAGComponent:
    def process(self, query, documents):
        # Your processing logic
        return processed_documents
```

2. **Integrate into the pipeline:**
```python
# In self_healing_rag_demo.py
from my_component import MyRAGComponent

class SelfHealingRAGSystem:
    def __init__(self):
        # ... existing code ...
        self.my_component = MyRAGComponent()
    
    def full_pipeline(self, query):
        # ... existing steps ...
        docs = self.my_component.process(query, docs)
        # ... continue pipeline ...
```

### Configuration Options

Edit `config.py` to customize:
- Model parameters (temperature, top_k)
- API endpoints and keys
- Prompt templates
- Component enabling/disabling
- Performance thresholds

### Adding New Document Sources

```python
# In sample_data.py or create your own loader
def load_custom_documents():
    # Load from your data source
    documents = []
    # ... loading logic ...
    return [Document(text=content, metadata=meta) for content, meta in your_data]

# In main system
system = SelfHealingRAGSystem()
custom_docs = load_custom_documents()
system.vector_index = VectorStoreIndex.from_documents(custom_docs)
```

## 📈 Performance Monitoring

### Built-in Metrics
- Query processing time
- Component activation rates
- Document filtering efficiency
- Learning system utilization
- User feedback scores

### Export and Analysis
```python
# Export session data
demo = InteractiveRAGDemo()
demo.export_results()  # Creates timestamped JSON file

# Analyze performance
stats = system.get_system_stats()
print(f"HyDE usage: {stats['hyde_usage_rate']}")
print(f"CRAG activation: {stats['crag_activation_rate']}")
```

## 🚀 Production Deployment

### Scaling Considerations
1. **Vector Database**: Use production vector DBs (Pinecone, Weaviate, Chroma)
2. **Caching**: Implement query and result caching
3. **Rate Limiting**: Add API rate limiting and retry logic
4. **Monitoring**: Use logging and metrics collection
5. **Security**: Implement authentication and input validation

### Docker Deployment
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "self_healing_rag_demo.py"]
```

### API Wrapper
```python
from fastapi import FastAPI
from self_healing_rag_demo import SelfHealingRAGSystem

app = FastAPI()
rag_system = SelfHealingRAGSystem()

@app.post("/query")
async def process_query(query: str):
    result = rag_system.full_pipeline(query)
    return {
        "answer": result["answer"],
        "confidence": result.get("confidence", 0.8),
        "sources": result.get("sources", [])
    }
```

## 🧪 Testing

### Run Unit Tests
```bash
python -m pytest tests/
```

### Benchmark Performance
```bash
python benchmark.py --queries sample_queries.json --output results.json
```

### Quality Evaluation
```bash
python evaluate.py --test-set evaluation_data.json --metric semantic_similarity
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes and test thoroughly
4. Submit a pull request with detailed description

### Development Setup
```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run code formatting
black .

# Run linting  
flake8 .

# Run tests
pytest
```

## 📚 References and Further Reading

- [RAG Paper](https://arxiv.org/abs/2005.11401) - Original RAG methodology
- [HyDE Paper](https://arxiv.org/abs/2212.10496) - Hypothetical Document Embeddings
- [CRAG Paper](https://arxiv.org/abs/2401.15884) - Corrective Retrieval Augmented Generation
- [DSPy Framework](https://dspy-docs.vercel.app/) - Declarative language model programming
- [LangGraph](https://langchain-ai.github.io/langgraph/) - Building language agent workflows
- [LlamaIndex](https://docs.llamaindex.ai/) - Data framework for LLM applications

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## ⚠️ Disclaimers

- This is an educational implementation for learning purposes
- Requires OpenAI API access (costs apply)  
- Web search features require additional API keys
- Performance may vary based on document corpus and query complexity
- Not optimized for production scale without modifications

## 🆘 Troubleshooting

### Common Issues

**"No OpenAI API key found"**
- Set your API key in environment variables or config.py
- Ensure key has sufficient credits and permissions

**"Error installing dependencies"**
- Use Python 3.9+
- Create a virtual environment
- Try: `pip install --upgrade pip setuptools`

**"Import errors"**
- Ensure all files are in the same directory
- Check that dependencies are installed correctly
- Verify Python path includes current directory

**"Slow performance"**
- Reduce `top_k` values in configuration
- Disable unnecessary components for testing
- Use smaller document corpus for development

### Getting Help

- Check the [Issues](https://github.com/subrata-samanta/Self-Healing-RAG/issues) page
- Review the troubleshooting section above  
- Test with the interactive demo first
- Verify API keys and internet connectivity

---

**Built with ❤️ for the AI community. Star ⭐ this repo if it helps you build better RAG systems!**

## Related projects

- [RL-Self-Improving-RAG](https://github.com/subrata-samanta/RL-Self-Improving-RAG): RAG with a document ranker trained by policy gradients
- [Adaptive-RAG](https://github.com/subrata-samanta/Adaptive-RAG): LangGraph agent that routes each question to a vector store or web search
- [Hybrid-Graph-RAG-Financial-Analyser](https://github.com/subrata-samanta/Hybrid-Graph-RAG-Financial-Analyser): Neo4j knowledge graph plus vector search over an annual report
