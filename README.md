# AI-AGENT: Simple Agentic AI System

A complete, educational implementation of an **Agentic AI System** with **RAG** (Retrieval Augmented Generation), **MCP** (Model Context Protocol), and core agent capabilities.

## 🎯 What This Is

This repository contains a fully functional agentic AI system that demonstrates:

- **🤖 Core Agent**: Autonomous reasoning and action-taking
- **📚 RAG Engine**: Knowledge retrieval with vector embeddings
- **🔧 MCP Server**: Tool execution and resource management
- **🛠️ Extensible Tools**: Easy-to-add custom tools

Perfect for learning, experimentation, and building your own AI agents!

---

## 📁 Project Structure

```
AI-AGENT/
├── src/
│   ├── agent/           # Core agent implementation
│   │   └── agent.py     # Agent class with ReAct pattern
│   ├── rag/             # RAG (Retrieval Augmented Generation)
│   │   └── rag_engine.py # Vector store and retrieval
│   ├── mcp/             # Model Context Protocol
│   │   └── mcp_server.py # Tool and resource management
│   ├── tools/           # Available tools
│   │   └── basic_tools.py # String, math, and utility tools
│   └── main.py          # Complete system integration
├── docs/                # Documentation
├── examples/            # Usage examples
├── tests/               # Test files
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

---

## 🧩 Components Explained

### 1. **Agent (Core Intelligence)**

**Location**: `src/agent/agent.py`

The **Agent** is the brain of the system. It follows the **ReAct** (Reasoning + Acting) pattern:

- **Thinks**: Analyzes tasks and decides which tools to use
- **Acts**: Executes tools to accomplish goals
- **Remembers**: Maintains conversation and action memory

**Key Features**:
- Tool registration and execution
- Memory management
- Multi-step task planning
- State export/import

**Example**:
```python
from src.agent.agent import Agent

agent = Agent(
    name="MyAgent",
    system_prompt="You are a helpful AI assistant"
)

# Register a tool
agent.register_tool(
    name="calculator",
    function=calculator_function,
    description="Perform calculations"
)

# Run a task
result = agent.run("Calculate 5 + 3")
```

**How it works**:
1. **Think Phase**: Agent analyzes the task and determines which tools are needed
2. **Act Phase**: Executes selected tools with appropriate parameters
3. **Observe Phase**: Checks results and decides if task is complete
4. **Loop**: Repeats until task is complete or max iterations reached

---

### 2. **RAG Engine (Knowledge Base)**

**Location**: `src/rag/rag_engine.py`

**RAG** (Retrieval Augmented Generation) enhances AI responses by retrieving relevant information before answering.

**Components**:
- **Document**: Represents text with metadata
- **SimpleVectorStore**: In-memory vector database
- **RAGEngine**: Orchestrates retrieval and augmentation

**How RAG Works**:
1. **Indexing**: Documents are converted to vector embeddings and stored
2. **Retrieval**: When you query, similar documents are found using cosine similarity
3. **Augmentation**: Retrieved documents are added as context to the prompt
4. **Generation**: LLM generates response with this additional context

**Example**:
```python
from src.rag.rag_engine import RAGEngine

rag = RAGEngine()

# Add knowledge
rag.add_document("AI agents are autonomous systems...")
rag.add_document("RAG improves accuracy by retrieving relevant context...")

# Query with context
result = rag.query("What is RAG?", top_k=2)
print(result["augmented_prompt"])  # Includes relevant context
print(result["sources"])           # Shows source documents
```

**Key Concepts**:
- **Vector Embeddings**: Text converted to numerical arrays that capture meaning
- **Semantic Search**: Find documents by meaning, not just keywords
- **Context Window**: Retrieved documents provide relevant background

---

### 3. **MCP Server (Tool System)**

**Location**: `src/mcp/mcp_server.py`

**MCP** (Model Context Protocol) is a standard for AI agents to interact with external systems.

**Components**:
- **MCPTool**: A callable function with metadata
- **MCPResource**: Data sources (APIs, databases, files)
- **MCPServer**: Manages tools and handles requests

**Tool Types**:
- `FUNCTION`: Simple functions
- `API`: External API calls
- `DATABASE`: Database queries
- `FILE_SYSTEM`: File operations
- `RESOURCE`: Data sources

**Example**:
```python
from src.mcp.mcp_server import MCPServer, ToolType

server = MCPServer("MyServer")

# Register a tool
def calculator(params):
    a = params["a"]
    b = params["b"]
    op = params["operation"]
    return eval(f"{a} {op} {b}")

server.register_tool(
    name="calculator",
    description="Perform arithmetic",
    handler=calculator,
    tool_type=ToolType.FUNCTION
)

# Call the tool
result = server.call_tool("calculator", {
    "a": 5,
    "b": 3,
    "operation": "+"
})
print(result)  # {"success": True, "result": 8}
```

**Why MCP Matters**:
- **Standardization**: Common protocol for tools
- **Security**: Controlled access to external systems
- **Monitoring**: Track tool usage and performance
- **Extensibility**: Easy to add new capabilities

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kaushal0808-08/AI-AGENT.git
cd AI-AGENT

# Install dependencies
pip install -r requirements.txt
```

### Run the Demo

```bash
# Run the complete system demo
python src/main.py
```

This will:
1. Initialize the agent, RAG, and MCP systems
2. Load sample documents into the knowledge base
3. Process a sample query
4. Show results and system stats
5. Export state to `output/` directory

### Basic Usage

```python
from src.main import AgenticAISystem

# Initialize the system
system = AgenticAISystem("MyAI")

# Add knowledge
system.add_knowledge([
    "Python is a programming language",
    "AI agents can automate tasks"
])

# Process a query
result = system.query("Tell me about Python")

# Check system status
status = system.get_system_status()
print(status)
```

---

## 🔧 Extending the System

### Add a Custom Tool

```python
# 1. Define your tool function
def my_custom_tool(params):
    input_text = params.get("text", "")
    # Your logic here
    return f"Processed: {input_text}"

# 2. Register with MCP server
system.mcp_server.register_tool(
    name="my_tool",
    description="Does something cool",
    handler=my_custom_tool,
    tool_type=ToolType.FUNCTION,
    parameters={
        "text": {"type": "string", "required": True}
    }
)

# 3. Register with agent
system.agent.register_tool(
    name="my_tool",
    function=lambda params: system.mcp_server.call_tool("my_tool", params),
    description="Does something cool"
)
```

### Add Documents to Knowledge Base

```python
# Single document
system.rag.add_document(
    content="Your document text here",
    metadata={"source": "manual", "date": "2024-01-01"}
)

# Multiple documents
documents = [
    "Document 1 content",
    "Document 2 content",
    "Document 3 content"
]
system.rag.add_documents_from_texts(documents)

# From a file
with open("knowledge.txt", "r") as f:
    content = f.read()
    system.rag.add_document(content)
```

---

## 📚 Key Concepts Explained

### What is an AI Agent?

An **AI agent** is an autonomous system that:
1. **Perceives** its environment (receives input)
2. **Reasons** about what to do (thinks)
3. **Acts** to achieve goals (uses tools)
4. **Learns** from outcomes (updates memory)

This is different from a simple chatbot because agents can:
- Use tools to interact with the world
- Plan multi-step tasks
- Maintain state and memory
- Make decisions autonomously

### What is RAG?

**RAG** (Retrieval Augmented Generation) solves a key problem: LLMs have limited knowledge.

**Without RAG**:
```
User: "What's in our Q3 report?"
LLM: "I don't have access to that information"
```

**With RAG**:
```
User: "What's in our Q3 report?"
System: [Retrieves Q3 report from knowledge base]
LLM: "Based on your Q3 report, revenue was..."
```

**The Process**:
1. Documents are split and converted to vectors (embeddings)
2. When you query, relevant documents are retrieved
3. Retrieved content is added to the prompt
4. LLM answers with this context

### What is MCP?

**MCP** (Model Context Protocol) is like a USB standard for AI tools.

**Without MCP**: Every agent implements tools differently
**With MCP**: Standard protocol for tools, resources, and capabilities

**Benefits**:
- **Reusability**: Write once, use in any MCP-compatible agent
- **Security**: Controlled access and permissions
- **Discovery**: Agents can list and learn about available tools
- **Monitoring**: Track usage, errors, and performance

---

## 🎓 Learning Path

1. **Start Here**: Run `python src/main.py` and read the output
2. **Agent**: Read `src/agent/agent.py` - understand think/act cycle
3. **RAG**: Read `src/rag/rag_engine.py` - see how retrieval works
4. **MCP**: Read `src/mcp/mcp_server.py` - understand tool management
5. **Integration**: Read `src/main.py` - see how it all connects
6. **Customize**: Add your own tools and knowledge

---

## 🔍 Example Use Cases

### 1. Document Q&A System
```python
# Load documents
system.add_knowledge(["Document 1", "Document 2"])

# Ask questions
result = system.query("What does document 1 say about X?")
```

### 2. Task Automation Agent
```python
# Register automation tools
system.agent.register_tool("send_email", email_function, "Send emails")
system.agent.register_tool("file_manager", file_function, "Manage files")

# Run automated task
system.query("Send a summary email of all PDF files")
```

### 3. Research Assistant
```python
# Add research tools
system.agent.register_tool("web_search", search_function, "Search the web")
system.agent.register_tool("summarize", summarize_function, "Summarize text")

# Research query
system.query("Research the latest AI trends and summarize")
```

---

## 🛠️ Configuration

### Vector Embedding Dimension

By default, the system uses 384-dimensional embeddings. To change:

```python
from src.rag.rag_engine import SimpleVectorStore, RAGEngine

vector_store = SimpleVectorStore(embedding_dim=512)
rag = RAGEngine(vector_store=vector_store)
```

### Agent Iteration Limit

Control how many think-act cycles the agent performs:

```python
result = agent.run("Task here", max_iterations=10)
```

### Logging Level

```python
import logging
logging.basicConfig(level=logging.DEBUG)  # More verbose
logging.basicConfig(level=logging.WARNING)  # Less verbose
```

---

## 🚦 Production Considerations

This is an **educational implementation**. For production:

### Use Real Embeddings
```python
# Replace simple embedding with:
# - OpenAI embeddings (text-embedding-ada-002)
# - Sentence Transformers (all-MiniLM-L6-v2)
# - Cohere embeddings
```

### Use Real Vector Databases
```python
# Replace SimpleVectorStore with:
# - Pinecone (cloud, scalable)
# - Weaviate (open source, semantic search)
# - Qdrant (high performance)
# - ChromaDB (simple, local)
```

### Add LLM Integration
```python
# Connect to real LLM:
# - Claude (Anthropic)
# - GPT-4 (OpenAI)
# - Llama (Meta)
```

### Add Authentication & Security
- API key management
- Tool access controls
- Rate limiting
- Input validation

---

## 📖 Additional Resources

- **Agent Patterns**: ReAct, Plan-and-Execute, ReWOO
- **Vector Databases**: [Pinecone Docs](https://docs.pinecone.io), [Weaviate Docs](https://weaviate.io/developers/weaviate)
- **MCP Specification**: [Model Context Protocol](https://modelcontextprotocol.io)
- **Embeddings**: [Sentence Transformers](https://www.sbert.net)

---

## 🤝 Contributing

This is a learning resource! Contributions welcome:

1. Fork the repository
2. Create a feature branch
3. Add your improvement
4. Submit a pull request

Ideas for contributions:
- More tools (web search, database, file I/O)
- Better embeddings
- Real LLM integration
- API endpoints (FastAPI)
- More examples
- Tests

---

## 📝 License

MIT License - feel free to use this code for learning and projects!

---

## ❓ FAQ

**Q: Can this agent really think?**
A: This demo uses rule-based reasoning. For true reasoning, integrate an LLM like Claude or GPT-4.

**Q: Why are embeddings so simple?**
A: For educational clarity. Use Sentence Transformers or OpenAI embeddings in production.

**Q: What's the difference between agent and MCP tools?**
A: Agents call tools to act. MCP is the standard protocol for how tools are registered and called.

**Q: Can I use this in production?**
A: This is educational. For production, use real embeddings, vector DBs, and add security/monitoring.

**Q: How do I add an LLM?**
A: In `agent.py`, replace the `think()` method to call Claude, GPT-4, or another LLM API.

---

## 🎉 Summary

This repository gives you:

✅ **Complete agentic AI system**  
✅ **RAG with vector search**  
✅ **MCP tool protocol**  
✅ **Extensible architecture**  
✅ **Clear, documented code**  
✅ **Ready to run examples**

Perfect for learning how modern AI agents work!

---

**Built with ❤️ for the AI community**

🌟 If you found this helpful, star the repo!  
🐛 Issues and questions welcome  
🤝 Contributions appreciated
