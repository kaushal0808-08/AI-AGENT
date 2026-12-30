"""
Main Integration: Bringing together Agent, RAG, and MCP

This demonstrates how all components work together to create a complete agentic AI system.
"""

import json
import logging
from pathlib import Path

from agent.agent import Agent
from rag.rag_engine import RAGEngine
from mcp.mcp_server import MCPServer, ToolType
from tools.basic_tools import BASIC_TOOLS

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class AgenticAISystem:
    """
    Complete Agentic AI System integrating:
    - Core Agent (reasoning and action)
    - RAG (knowledge retrieval)
    - MCP (tool execution)
    """

    def __init__(self, name: str = "AgenticAI"):
        self.name = name
        logger.info(f"Initializing {name} system...")

        # Initialize RAG engine
        self.rag = RAGEngine()
        logger.info("RAG engine initialized")

        # Initialize MCP server
        self.mcp_server = MCPServer(f"{name}-MCP")
        self._register_mcp_tools()
        logger.info("MCP server initialized")

        # Initialize Agent
        self.agent = Agent(
            name=f"{name}-Agent",
            system_prompt="""You are an intelligent AI agent with access to:
            1. A knowledge base (RAG) for retrieving relevant information
            2. Various tools (MCP) for performing actions
            3. The ability to reason and plan multi-step tasks
            """
        )
        self._register_agent_tools()
        logger.info("Agent initialized")

        logger.info(f"{name} system ready!")

    def _register_mcp_tools(self):
        """Register tools in MCP server"""
        for tool_name, tool_config in BASIC_TOOLS.items():
            self.mcp_server.register_tool(
                name=tool_name,
                description=tool_config["description"],
                handler=tool_config["function"],
                tool_type=ToolType.FUNCTION,
                parameters=tool_config["parameters"]
            )

    def _register_agent_tools(self):
        """Register tools with the agent"""
        # Register MCP tools with agent
        for tool_name, tool_config in BASIC_TOOLS.items():
            def make_mcp_wrapper(name):
                def wrapper(params):
                    return self.mcp_server.call_tool(name, params)
                return wrapper

            self.agent.register_tool(
                name=tool_name,
                function=make_mcp_wrapper(tool_name),
                description=tool_config["description"]
            )

        # Register RAG query as a tool
        def rag_query_wrapper(params):
            query = params.get("query", "")
            return self.rag.query(query, top_k=3)

        self.agent.register_tool(
            name="search_knowledge",
            function=rag_query_wrapper,
            description="Search the knowledge base for relevant information"
        )

    def add_knowledge(self, documents: list[str], metadatas: list[dict] = None):
        """Add documents to the knowledge base"""
        logger.info(f"Adding {len(documents)} documents to knowledge base")
        return self.rag.add_documents_from_texts(documents, metadatas)

    def query(self, task: str, context: dict = None) -> dict:
        """
        Process a query through the full agentic system

        Args:
            task: The task or query to process
            context: Additional context

        Returns:
            Complete result with agent reasoning, actions, and RAG context
        """
        logger.info(f"Processing query: {task}")

        # First, check if RAG has relevant context
        rag_results = self.rag.query(task, top_k=2, return_sources=True)

        # Enhance context with RAG results
        enhanced_context = context or {}
        enhanced_context["rag_context"] = rag_results

        # Run the agent
        agent_result = self.agent.run(task, enhanced_context)

        # Combine results
        final_result = {
            "query": task,
            "agent_result": agent_result,
            "rag_context": rag_results,
            "mcp_stats": self.mcp_server.get_stats()
        }

        return final_result

    def get_system_status(self) -> dict:
        """Get status of all system components"""
        return {
            "system_name": self.name,
            "agent": {
                "name": self.agent.name,
                "tools": len(self.agent.tools),
                "memory_items": len(self.agent.memory)
            },
            "rag": {
                "documents": len(self.rag.vector_store.documents),
                "queries": len(self.rag.query_history)
            },
            "mcp": self.mcp_server.get_stats()
        }

    def export_state(self, directory: str):
        """Export system state to files"""
        output_dir = Path(directory)
        output_dir.mkdir(exist_ok=True)

        # Export agent state
        agent_state = self.agent.export_state()
        with open(output_dir / "agent_state.json", 'w') as f:
            json.dump(agent_state, f, indent=2)

        # Export RAG knowledge base
        self.rag.export_knowledge_base(str(output_dir / "knowledge_base.json"))

        # Export MCP configuration
        self.mcp_server.export_config(str(output_dir / "mcp_config.json"))

        logger.info(f"System state exported to {directory}")


def demo():
    """Demonstration of the complete system"""
    print("=" * 60)
    print("AGENTIC AI SYSTEM DEMO")
    print("=" * 60)

    # Initialize system
    system = AgenticAISystem("DemoSystem")

    # Add knowledge to RAG
    knowledge_docs = [
        "Artificial Intelligence agents are autonomous systems that perceive their environment and take actions to achieve specific goals.",
        "RAG (Retrieval Augmented Generation) enhances AI responses by retrieving relevant information from a knowledge base before generating answers.",
        "The Model Context Protocol (MCP) is a standard that allows AI agents to securely interact with external tools, APIs, and data sources.",
        "Vector embeddings convert text into numerical representations that capture semantic meaning, enabling similarity search.",
        "Agent reasoning involves breaking down complex tasks into smaller steps, using available tools, and adapting based on feedback."
    ]

    system.add_knowledge(knowledge_docs)
    print(f"\n✓ Added {len(knowledge_docs)} documents to knowledge base")

    # Test query
    print("\n" + "=" * 60)
    print("QUERY TEST")
    print("=" * 60)

    test_query = "Explain what RAG is and calculate the sum of numbers 10, 20, 30"
    print(f"\nQuery: {test_query}\n")

    result = system.query(test_query)

    print("\n--- RAG Context ---")
    if result["rag_context"]["sources"]:
        for i, source in enumerate(result["rag_context"]["sources"], 1):
            print(f"\n{i}. Relevance: {source['relevance_score']:.3f}")
            print(f"   Content: {source['content'][:100]}...")

    print("\n--- Agent Execution ---")
    print(f"Status: {result['agent_result']['status']}")
    print(f"Iterations: {len(result['agent_result']['iterations'])}")

    print("\n--- System Status ---")
    status = system.get_system_status()
    print(json.dumps(status, indent=2))

    # Export state
    print("\n" + "=" * 60)
    system.export_state("output")
    print("✓ System state exported to 'output' directory")

    print("\n" + "=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    demo()
