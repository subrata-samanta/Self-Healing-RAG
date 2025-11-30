from llama_index.core import VectorStoreIndex, Document
from llama_index.core.prompts import PromptTemplate

class LearningManager:
    def __init__(self):
        self.good_examples = []
        self.index = None

    def add_good_example(self, query, answer):
        """Called when user gives thumbs-up"""
        doc = Document(text=f"Q: {query}\nA: {answer}")
        self.good_examples.append(doc)
        # Re-index (in production, use an incremental update capable DB)
        self.index = VectorStoreIndex.from_documents(self.good_examples)

    def get_dynamic_prompt(self, current_query):
        if not self.index:
            return ""
            
        # Retrieve similar past successful examples
        retriever = self.index.as_retriever(similarity_top_k=2)
        nodes = retriever.retrieve(current_query)
        
        examples_text = "\n\n".join([n.text for n in nodes])
        return f"Here are examples of how to answer correctly:\n{examples_text}"

# Usage in your pipeline
# manager = LearningManager()
# few_shot_context = manager.get_dynamic_prompt(user_query)
# final_prompt = f"{few_shot_context}\n\nQuestion: {user_query}..."


