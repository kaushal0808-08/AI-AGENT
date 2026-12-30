"""
AI-AGENT: A Simple Agentic AI System

This package provides a complete agentic AI framework with:
- Core Agent (reasoning and action)
- RAG (Retrieval Augmented Generation)
- MCP (Model Context Protocol) server
"""

__version__ = "1.0.0"
__author__ = "AI-AGENT Contributors"

from .agent.agent import Agent
from .rag.rag_engine import RAGEngine
from .mcp.mcp_server import MCPServer
from .main import AgenticAISystem

__all__ = ["Agent", "RAGEngine", "MCPServer", "AgenticAISystem"]
