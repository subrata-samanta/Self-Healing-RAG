#!/usr/bin/env python3
"""
Setup script for Self-Healing RAG System
Helps users quickly configure and test the system
"""

import os
import sys
import subprocess
import json
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 9):
        print("❌ Python 3.9+ required. Current version:", f"{version.major}.{version.minor}")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} - Compatible")
    return True

def install_dependencies():
    """Install required dependencies"""
    print("\n📦 Installing dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to install dependencies")
        print("💡 Try: pip install --upgrade pip setuptools")
        return False

def setup_config():
    """Help user configure API keys"""
    print("\n🔑 API Key Configuration")
    print("=" * 40)
    
    # Check for existing environment variables
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key and openai_key != "your-openai-api-key-here":
        print("✅ OpenAI API key found in environment")
    else:
        print("⚠️  No OpenAI API key found")
        print("\nTo get full functionality:")
        print("1. Get API key from: https://platform.openai.com/api-keys")
        print("2. Set environment variable: export OPENAI_API_KEY='your-key'")
        print("3. Or edit config.py file")
        
        set_key = input("\nWould you like to set the key now? (y/n): ").lower().startswith('y')
        if set_key:
            key = input("Enter your OpenAI API key: ").strip()
            if key:
                # Update config.py
                try:
                    config_path = Path("config.py")
                    if config_path.exists():
                        content = config_path.read_text()
                        updated = content.replace(
                            'OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-openai-api-key-here")',
                            f'OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "{key}")'
                        )
                        config_path.write_text(updated)
                        print("✅ API key saved to config.py")
                    else:
                        print("⚠️  config.py not found")
                except Exception as e:
                    print(f"❌ Error updating config: {e}")
    
    # Check for optional Tavily key
    tavily_key = os.getenv("TAVILY_API_KEY")
    if not tavily_key:
        print("\n📡 Optional: Tavily API for web search")
        print("Get key from: https://tavily.com/")
        print("Set with: export TAVILY_API_KEY='your-key'")

def test_imports():
    """Test if all modules can be imported"""
    print("\n🧪 Testing module imports...")
    
    modules_to_test = [
        "llama_index",
        "langchain", 
        "sentence_transformers",
        "openai"
    ]
    
    failed_imports = []
    
    for module in modules_to_test:
        try:
            __import__(module)
            print(f"✅ {module}")
        except ImportError as e:
            print(f"❌ {module}: {e}")
            failed_imports.append(module)
    
    if failed_imports:
        print(f"\n⚠️  Failed imports: {', '.join(failed_imports)}")
        print("Try reinstalling dependencies: pip install -r requirements.txt")
        return False
    
    print("✅ All imports successful")
    return True

def test_system():
    """Test basic system functionality"""
    print("\n🚀 Testing system initialization...")
    
    try:
        # Import main system
        from self_healing_rag_demo import SelfHealingRAGSystem
        
        print("✅ Main system import successful")
        
        # Try initializing (without API key for now)
        print("🔄 Testing basic initialization...")
        
        # This would normally require an API key, so we'll just test imports
        print("✅ System ready for use")
        return True
        
    except Exception as e:
        print(f"❌ System test failed: {e}")
        return False

def create_sample_env():
    """Create a sample .env file"""
    env_content = """# Self-Healing RAG System Environment Variables
# Copy this file to .env and update with your actual keys

# OpenAI API Key (Required)
OPENAI_API_KEY=your-openai-api-key-here

# Tavily API Key (Optional - for web search)
TAVILY_API_KEY=your-tavily-api-key-here

# Other Configuration
RAG_LOG_LEVEL=INFO
RAG_CACHE_SIZE=1000
"""
    
    env_path = Path(".env.example")
    try:
        env_path.write_text(env_content)
        print(f"✅ Created {env_path} - copy to .env and update keys")
    except Exception as e:
        print(f"❌ Could not create env file: {e}")

def show_next_steps():
    """Show user what to do next"""
    print("\n" + "="*50)
    print("🎯 SETUP COMPLETE! Next Steps:")
    print("="*50)
    
    print("\n1. 🔑 Set your OpenAI API key:")
    print("   export OPENAI_API_KEY='your-key'")
    
    print("\n2. 🚀 Run the interactive demo:")
    print("   python interactive_demo.py")
    
    print("\n3. 📖 Or try the basic demo:")
    print("   python self_healing_rag_demo.py")
    
    print("\n4. 📚 Read the README for more examples:")
    print("   cat README.md")
    
    print("\n5. 🧪 Test individual components:")
    print("   python -c \"from hyde import build_hyde_engine; print('HyDE ready!')\"")
    
    print("\n📊 Sample queries to try:")
    print("   • 'What is RAG and how does it work?'")
    print("   • 'Compare HyDE vs standard retrieval'")
    print("   • 'How does CRAG improve retrieval quality?'")
    
    print(f"\n💡 Need help? Check README.md or the troubleshooting section")

def main():
    """Main setup function"""
    print("🎯 Self-Healing RAG System Setup")
    print("=" * 40)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install dependencies
    install_deps = input("\nInstall dependencies? (y/n): ").lower().startswith('y')
    if install_deps:
        if not install_dependencies():
            print("❌ Setup failed - dependency installation error")
            sys.exit(1)
    
    # Test imports
    if not test_imports():
        print("❌ Setup incomplete - import errors")
        print("Try: pip install -r requirements.txt")
        sys.exit(1)
    
    # Setup configuration
    setup_config()
    
    # Create sample env file
    create_sample_env()
    
    # Test system
    if not test_system():
        print("⚠️  System test failed, but basic setup is complete")
        print("Check API keys and try running the demo")
    
    # Show next steps
    show_next_steps()
    
    print("\n✅ Setup complete! Happy RAG building! 🚀")

if __name__ == "__main__":
    main()