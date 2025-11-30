#!/usr/bin/env python3
"""
Interactive Command-Line Interface for Self-Healing RAG System Demo

This script provides an interactive way to explore and test the different
components of the self-healing RAG system.

Usage: python interactive_demo.py
"""

import os
import sys
import json
from datetime import datetime
from typing import Dict, List, Any, Optional

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.prompt import Prompt, Confirm
    from rich.progress import Progress, SpinnerColumn, TextColumn
    from rich.markdown import Markdown
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    print("Note: Install 'rich' for better formatting: pip install rich")

# Import our main system
try:
    from self_healing_rag_demo import SelfHealingRAGSystem
    from sample_data import get_sample_queries, get_feedback_examples
    from config import OPENAI_API_KEY
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Make sure all required files are present and dependencies are installed.")
    sys.exit(1)

class InteractiveRAGDemo:
    """Interactive command-line interface for RAG system demo"""
    
    def __init__(self):
        self.console = Console() if RICH_AVAILABLE else None
        self.rag_system = None
        self.session_results = []
        self.session_start = datetime.now()
        
    def print_formatted(self, text: str, style: str = ""):
        """Print with formatting if Rich is available, otherwise plain text"""
        if self.console:
            self.console.print(text, style=style)
        else:
            print(text)
    
    def print_panel(self, text: str, title: str = "", style: str = ""):
        """Print panel if Rich available, otherwise formatted text"""
        if self.console:
            self.console.print(Panel(text, title=title, style=style))
        else:
            print(f"\n=== {title} ===")
            print(text)
            print("=" * (len(title) + 8))
    
    def get_input(self, prompt: str, default: str = None) -> str:
        """Get user input with Rich prompt if available"""
        if RICH_AVAILABLE:
            return Prompt.ask(prompt, default=default)
        else:
            user_input = input(f"{prompt}: ")
            return user_input if user_input else (default or "")
    
    def get_confirmation(self, prompt: str, default: bool = True) -> bool:
        """Get yes/no confirmation from user"""
        if RICH_AVAILABLE:
            return Confirm.ask(prompt, default=default)
        else:
            response = input(f"{prompt} (y/n): ").lower()
            return response.startswith('y') if response else default
    
    def show_welcome(self):
        """Display welcome message and system overview"""
        welcome_text = """
🎯 Welcome to the Self-Healing RAG System Interactive Demo!

This system demonstrates the complete architecture of a production-ready
Retrieval-Augmented Generation system with self-correction capabilities.

🔧 SYSTEM COMPONENTS:
• HyDE: Hypothetical Document Embeddings for better retrieval
• Query Decomposition: Breaking complex queries into atomic parts
• CRAG: Corrective RAG with document relevance grading
• Cross-Encoder Reranking: Precision document scoring
• Dynamic Learning: Few-shot learning from successful examples
• DSPy Integration: Automated prompt optimization

📚 SAMPLE KNOWLEDGE BASE:
The system includes 10 comprehensive documents covering RAG concepts,
from basic principles to advanced optimization techniques.

⚙️ REQUIREMENTS:
- OpenAI API key (set in config.py or environment)
- Internet connection for some advanced features
"""
        
        self.print_panel(welcome_text, "Self-Healing RAG System Demo", "green")
    
    def initialize_system(self):
        """Initialize the RAG system with user configuration"""
        self.print_formatted("\n🚀 Initializing Self-Healing RAG System...", "yellow")
        
        # Check for API key
        api_key = os.getenv("OPENAI_API_KEY", OPENAI_API_KEY)
        if not api_key or api_key == "your-openai-api-key-here":
            self.print_formatted("⚠️  No OpenAI API key found!", "red")
            api_key = self.get_input("Enter your OpenAI API key (or press Enter to use demo mode)")
            
            if not api_key:
                self.print_formatted("📝 Running in demo mode (limited functionality)", "yellow")
        
        try:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=self.console
            ) if self.console else None as progress:
                
                if progress:
                    task = progress.add_task("Loading system components...", total=None)
                
                self.rag_system = SelfHealingRAGSystem(openai_api_key=api_key if api_key else None)
                
                if progress:
                    progress.stop()
            
            self.print_formatted("✅ System initialized successfully!", "green")
            return True
            
        except Exception as e:
            self.print_formatted(f"❌ Error initializing system: {e}", "red")
            self.print_formatted("💡 Check your API key and internet connection", "yellow")
            return False
    
    def show_main_menu(self) -> str:
        """Display main menu and get user choice"""
        menu_text = """
Select an option:

1. 📝 Enter custom query
2. 🎲 Try sample queries 
3. 🧪 Component testing mode
4. 📊 View system statistics
5. 🔄 Reset system and clear learning
6. 💾 Export session results
7. ❓ Help and documentation
8. 🚪 Exit

"""
        
        if self.console:
            self.console.print(Panel(menu_text, title="Main Menu", style="blue"))
        else:
            print(menu_text)
        
        choice = self.get_input("Enter your choice (1-8)", "1")
        return choice
    
    def handle_custom_query(self):
        """Handle custom user query"""
        self.print_formatted("\n📝 Custom Query Mode", "blue bold")
        
        query = self.get_input("Enter your question about RAG systems")
        if not query:
            self.print_formatted("No query entered.", "yellow")
            return
        
        # Ask about component preferences
        use_advanced = self.get_confirmation("Use all advanced components (HyDE, CRAG, etc.)?", True)
        
        self.print_formatted(f"\n🔄 Processing query: '{query}'", "green")
        
        try:
            if self.console:
                with self.console.status("[bold green]Processing query..."):
                    result = self.rag_system.full_pipeline(query)
            else:
                print("Processing query...")
                result = self.rag_system.full_pipeline(query)
            
            self.display_result(result)
            self.session_results.append(result)
            
            # Ask for feedback
            if self.get_confirmation("Was this answer helpful?", True):
                self.rag_system.learning_manager.add_good_example(query, result["answer"])
                self.print_formatted("✅ Added to learning examples!", "green")
                
        except Exception as e:
            self.print_formatted(f"❌ Error processing query: {e}", "red")
    
    def handle_sample_queries(self):
        """Run through predefined sample queries"""
        self.print_formatted("\n🎲 Sample Queries Mode", "blue bold")
        
        sample_queries = get_sample_queries()
        
        # Show available queries
        if self.console:
            table = Table(title="Available Sample Queries")
            table.add_column("ID", style="cyan", width=3)
            table.add_column("Query", style="white", width=50)
            table.add_column("Complexity", style="yellow", width=10)
            
            for i, query_data in enumerate(sample_queries, 1):
                table.add_row(
                    str(i), 
                    query_data["query"][:47] + "..." if len(query_data["query"]) > 50 else query_data["query"],
                    query_data["complexity"]
                )
            
            self.console.print(table)
        else:
            print("\nAvailable Sample Queries:")
            for i, query_data in enumerate(sample_queries, 1):
                print(f"{i}. {query_data['query']} [{query_data['complexity']}]")
        
        choice = self.get_input("Select query by number (or 'all' for all queries)", "1")
        
        if choice.lower() == "all":
            self.print_formatted("🔄 Running all sample queries...", "green")
            for query_data in sample_queries:
                self.print_formatted(f"\n▶️  Query: {query_data['query']}", "cyan")
                try:
                    result = self.rag_system.full_pipeline(query_data["query"])
                    self.display_result(result, show_full=False)
                    self.session_results.append(result)
                except Exception as e:
                    self.print_formatted(f"❌ Error: {e}", "red")
        else:
            try:
                index = int(choice) - 1
                if 0 <= index < len(sample_queries):
                    query_data = sample_queries[index]
                    self.print_formatted(f"\n▶️  Selected: {query_data['query']}", "cyan")
                    result = self.rag_system.full_pipeline(query_data["query"])
                    self.display_result(result)
                    self.session_results.append(result)
                else:
                    self.print_formatted("Invalid selection.", "red")
            except ValueError:
                self.print_formatted("Invalid input. Please enter a number.", "red")
    
    def handle_component_testing(self):
        """Test individual components"""
        self.print_formatted("\n🧪 Component Testing Mode", "blue bold")
        
        components_menu = """
Select component to test:

1. 🧠 HyDE (Hypothetical Document Embeddings)
2. 🔧 Query Decomposition
3. 🔍 CRAG (Corrective RAG)
4. 🎯 Cross-Encoder Reranking
5. 📚 Dynamic Learning System
6. 📊 All Components Comparison

"""
        
        if self.console:
            self.console.print(Panel(components_menu, title="Component Testing", style="blue"))
        else:
            print(components_menu)
        
        choice = self.get_input("Enter choice (1-6)", "1")
        query = self.get_input("Enter test query", "What is RAG?")
        
        if choice == "1":
            self.test_hyde(query)
        elif choice == "2":
            self.test_query_decomposition(query)
        elif choice == "3":
            self.test_crag(query)
        elif choice == "4":
            self.test_reranking(query)
        elif choice == "5":
            self.test_learning_system(query)
        elif choice == "6":
            self.test_all_components(query)
    
    def test_hyde(self, query: str):
        """Test HyDE component specifically"""
        self.print_formatted("🧠 Testing HyDE vs Standard Retrieval", "yellow")
        
        try:
            # Standard retrieval
            standard_docs = self.rag_system.enhanced_retrieve(query, use_hyde=False)
            
            # HyDE retrieval  
            hyde_docs = self.rag_system.enhanced_retrieve(query, use_hyde=True)
            
            self.print_formatted("\n📋 Standard Retrieval Results:", "cyan")
            for i, doc in enumerate(standard_docs[:2]):
                self.print_formatted(f"{i+1}. {doc.page_content[:100]}...", "white")
            
            self.print_formatted("\n🧠 HyDE Retrieval Results:", "cyan")
            for i, doc in enumerate(hyde_docs[:2]):
                self.print_formatted(f"{i+1}. {doc.page_content[:100]}...", "white")
                
        except Exception as e:
            self.print_formatted(f"❌ Error testing HyDE: {e}", "red")
    
    def test_query_decomposition(self, query: str):
        """Test query decomposition"""
        self.print_formatted("🔧 Testing Query Decomposition", "yellow")
        
        try:
            from query_decomposition import plan_query
            sub_queries = plan_query(query)
            
            if len(sub_queries) > 1:
                self.print_formatted(f"✅ Query decomposed into {len(sub_queries)} parts:", "green")
                for i, sq in enumerate(sub_queries, 1):
                    self.print_formatted(f"  {i}. {sq}", "white")
            else:
                self.print_formatted("➡️ Query doesn't need decomposition", "yellow")
                
        except Exception as e:
            self.print_formatted(f"❌ Error testing decomposition: {e}", "red")
    
    def test_crag(self, query: str):
        """Test CRAG component"""
        self.print_formatted("🔍 Testing CRAG Document Grading", "yellow")
        
        try:
            docs = self.rag_system.enhanced_retrieve(query, use_hyde=False)
            filtered_docs, status = self.rag_system.apply_crag(query, docs)
            
            self.print_formatted(f"📊 Documents: {len(docs)} → {len(filtered_docs)}", "cyan")
            self.print_formatted(f"📋 Status: {status}", "white")
            
        except Exception as e:
            self.print_formatted(f"❌ Error testing CRAG: {e}", "red")
    
    def test_reranking(self, query: str):
        """Test reranking component"""
        self.print_formatted("🎯 Testing Cross-Encoder Reranking", "yellow")
        
        try:
            docs = self.rag_system.enhanced_retrieve(query, use_hyde=False, top_k=10)
            reranked = self.rag_system.apply_reranking(query, docs, top_k=3)
            
            self.print_formatted(f"📊 Reranked: {len(docs)} → {len(reranked)} documents", "cyan")
            
            for i, doc in enumerate(reranked):
                self.print_formatted(f"{i+1}. {doc.page_content[:80]}...", "white")
                
        except Exception as e:
            self.print_formatted(f"❌ Error testing reranking: {e}", "red")
    
    def test_learning_system(self, query: str):
        """Test dynamic learning system"""
        self.print_formatted("📚 Testing Dynamic Learning System", "yellow")
        
        try:
            # Add some example successful interactions
            examples = get_feedback_examples()
            for example in examples[:2]:
                self.rag_system.learning_manager.add_good_example(example["query"], example["answer"])
            
            # Test dynamic prompting
            context = self.rag_system.apply_dynamic_prompting(query)
            
            if context:
                self.print_formatted("✅ Found relevant learning examples:", "green")
                self.print_formatted(context[:200] + "...", "white")
            else:
                self.print_formatted("➡️ No relevant examples found", "yellow")
                
        except Exception as e:
            self.print_formatted(f"❌ Error testing learning: {e}", "red")
    
    def test_all_components(self, query: str):
        """Test all components with comparison"""
        self.print_formatted("📊 Testing All Components", "yellow")
        
        # Run complete pipeline
        result = self.rag_system.full_pipeline(query)
        self.display_result(result, show_full=True)
    
    def display_result(self, result: Dict[str, Any], show_full: bool = True):
        """Display query result in formatted manner"""
        if self.console and show_full:
            # Create detailed table
            table = Table(title=f"Query Results: '{result['query'][:50]}...'")
            table.add_column("Metric", style="cyan")
            table.add_column("Value", style="white")
            
            table.add_row("Processing Time", f"{result['processing_time']:.2f}s")
            table.add_row("Documents Found", str(result['documents_found']))
            table.add_row("Documents Filtered", str(result['documents_filtered']))
            table.add_row("Final Documents", str(result['final_documents']))
            table.add_row("Components Used", ", ".join(result['components_used']))
            
            self.console.print(table)
            
            # Show answer
            answer_panel = Panel(
                Markdown(result['answer']),
                title="Generated Answer",
                style="green"
            )
            self.console.print(answer_panel)
            
        else:
            # Simple text format
            print(f"\n📊 Results for: {result['query']}")
            print(f"⏱️  Processing Time: {result['processing_time']:.2f}s")
            print(f"📄 Documents: {result['documents_found']} → {result['final_documents']}")
            print(f"🔧 Components: {', '.join(result['components_used'])}")
            print(f"\n💡 Answer:\n{result['answer']}\n")
    
    def show_statistics(self):
        """Display system statistics"""
        self.print_formatted("\n📊 System Statistics", "blue bold")
        
        stats = self.rag_system.get_system_stats()
        
        if self.console:
            table = Table(title="System Performance Statistics")
            table.add_column("Metric", style="cyan")
            table.add_column("Value", style="white")
            
            for key, value in stats.items():
                formatted_key = key.replace('_', ' ').title()
                table.add_row(formatted_key, str(value))
            
            self.console.print(table)
        else:
            for key, value in stats.items():
                print(f"{key.replace('_', ' ').title()}: {value}")
        
        # Session statistics
        if self.session_results:
            self.print_formatted(f"\n📈 Session Statistics:", "yellow")
            self.print_formatted(f"Queries in this session: {len(self.session_results)}")
            avg_time = sum(r['processing_time'] for r in self.session_results) / len(self.session_results)
            self.print_formatted(f"Average processing time: {avg_time:.2f}s")
    
    def export_results(self):
        """Export session results to JSON"""
        if not self.session_results:
            self.print_formatted("No results to export.", "yellow")
            return
        
        filename = f"rag_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        export_data = {
            "session_start": self.session_start.isoformat(),
            "session_end": datetime.now().isoformat(),
            "total_queries": len(self.session_results),
            "system_stats": self.rag_system.get_system_stats(),
            "results": self.session_results
        }
        
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)
            
            self.print_formatted(f"✅ Results exported to {filename}", "green")
        except Exception as e:
            self.print_formatted(f"❌ Error exporting results: {e}", "red")
    
    def show_help(self):
        """Display help and documentation"""
        help_text = """
🔧 SYSTEM COMPONENTS EXPLAINED:

• HyDE (Hypothetical Document Embeddings): Generates hypothetical documents 
  to improve retrieval accuracy by bridging query-document gaps.

• Query Decomposition: Breaks complex questions into atomic sub-queries 
  for comprehensive coverage.

• CRAG (Corrective RAG): Grades retrieved documents for relevance and 
  triggers corrective actions for poor results.

• Cross-Encoder Reranking: Provides precise document scoring using 
  query-document pair analysis.

• Dynamic Learning: Learns from successful query-answer pairs to improve 
  future responses through few-shot examples.

🎯 USAGE TIPS:

1. Start with simple queries to understand basic functionality
2. Try complex comparative questions to see decomposition in action
3. Use component testing to understand individual features
4. Provide feedback to help the learning system improve
5. Export results to analyze system performance over time

📚 SAMPLE QUERIES TO TRY:

• "What is RAG and how does it work?"
• "Compare HyDE vs standard retrieval methods"
• "How does CRAG improve retrieval quality?"
• "What are the benefits of cross-encoder reranking?"

🔑 REQUIREMENTS:

• OpenAI API key for full functionality
• Internet connection for web search features
• Python 3.9+ with required dependencies
"""
        
        self.print_panel(help_text, "Help & Documentation", "blue")
    
    def reset_system(self):
        """Reset system and clear learning examples"""
        if self.get_confirmation("This will clear all learned examples. Continue?", False):
            self.rag_system.learning_manager.good_examples = []
            self.rag_system.learning_manager.index = None
            self.session_results = []
            
            # Reset statistics
            for key in self.rag_system.query_stats:
                self.rag_system.query_stats[key] = 0
            
            self.print_formatted("✅ System reset complete", "green")
    
    def run(self):
        """Run the interactive demo"""
        self.show_welcome()
        
        if not self.initialize_system():
            return
        
        while True:
            try:
                choice = self.show_main_menu()
                
                if choice == "1":
                    self.handle_custom_query()
                elif choice == "2":
                    self.handle_sample_queries()
                elif choice == "3":
                    self.handle_component_testing()
                elif choice == "4":
                    self.show_statistics()
                elif choice == "5":
                    self.reset_system()
                elif choice == "6":
                    self.export_results()
                elif choice == "7":
                    self.show_help()
                elif choice == "8":
                    self.print_formatted("👋 Thanks for using the Self-Healing RAG Demo!", "green")
                    break
                else:
                    self.print_formatted("Invalid choice. Please select 1-8.", "red")
                
                # Pause between operations
                if choice != "8":
                    input("\nPress Enter to continue...")
                
            except KeyboardInterrupt:
                self.print_formatted("\n\n👋 Goodbye!", "green")
                break
            except Exception as e:
                self.print_formatted(f"❌ Unexpected error: {e}", "red")
                if not self.get_confirmation("Continue despite error?", True):
                    break

if __name__ == "__main__":
    demo = InteractiveRAGDemo()
    demo.run()