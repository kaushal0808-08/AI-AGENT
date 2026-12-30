"""
RAG (Retrieval Augmented Generation) Engine
Implements document retrieval with vector embeddings for context-aware responses.
"""

import json
import logging
import numpy as np
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Document:
    """Represents a document with text content and metadata"""

    def __init__(self, content: str, metadata: Optional[Dict] = None, doc_id: Optional[str] = None):
        self.id = doc_id or f"doc_{datetime.now().timestamp()}"
        self.content = content
        self.metadata = metadata or {}
        self.embedding: Optional[np.ndarray] = None
        self.created_at = datetime.now().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "metadata": self.metadata,
            "created_at": self.created_at
        }


class SimpleVectorStore:
    """
    Simple in-memory vector store for document embeddings.

    In production, you'd use:
    - Pinecone
    - Weaviate
    - Qdrant
    - ChromaDB
    - FAISS
    """

    def __init__(self, embedding_dim: int = 384):
        self.embedding_dim = embedding_dim
        self.documents: List[Document] = []
        self.embeddings: Optional[np.ndarray] = None
        logger.info(f"VectorStore initialized with dimension {embedding_dim}")

    def add_document(self, document: Document):
        """Add a document to the vector store"""
        if document.embedding is None:
            raise ValueError("Document must have an embedding")

        if document.embedding.shape[0] != self.embedding_dim:
            raise ValueError(f"Embedding dimension mismatch: expected {self.embedding_dim}, got {document.embedding.shape[0]}")

        self.documents.append(document)

        # Update embeddings matrix
        if self.embeddings is None:
            self.embeddings = document.embedding.reshape(1, -1)
        else:
            self.embeddings = np.vstack([self.embeddings, document.embedding])

        logger.info(f"Document {document.id} added to vector store")

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> List[tuple[Document, float]]:
        """
        Search for similar documents using cosine similarity

        Args:
            query_embedding: Query vector
            top_k: Number of top results to return

        Returns:
            List of (Document, similarity_score) tuples
        """
        if self.embeddings is None or len(self.documents) == 0:
            logger.warning("Vector store is empty")
            return []

        # Compute cosine similarity
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        doc_norms = self.embeddings / (np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-8)
        similarities = np.dot(doc_norms, query_norm)

        # Get top k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = [(self.documents[idx], float(similarities[idx])) for idx in top_indices]
        logger.info(f"Found {len(results)} similar documents")

        return results

    def get_all_documents(self) -> List[Document]:
        """Get all documents in the store"""
        return self.documents

    def clear(self):
        """Clear all documents from the store"""
        self.documents = []
        self.embeddings = None
        logger.info("Vector store cleared")


class RAGEngine:
    """
    RAG Engine that combines retrieval with generation.

    The RAG pattern:
    1. Retrieve: Find relevant documents from vector store
    2. Augment: Add retrieved context to the prompt
    3. Generate: Use LLM to generate response with context
    """

    def __init__(self, vector_store: Optional[SimpleVectorStore] = None):
        self.vector_store = vector_store or SimpleVectorStore()
        self.query_history: List[Dict] = []
        logger.info("RAG Engine initialized")

    def create_embedding(self, text: str) -> np.ndarray:
        """
        Create a simple embedding for text.

        In production, use:
        - OpenAI embeddings
        - Cohere embeddings
        - Sentence Transformers (all-MiniLM-L6-v2)
        - Claude embeddings (when available)

        This is a simple demo using character frequency.
        """
        # Simple demo embedding: character frequency vector
        # Normalize to fixed dimension
        embedding = np.zeros(self.vector_store.embedding_dim)

        for i, char in enumerate(text.lower()[:self.vector_store.embedding_dim]):
            embedding[i] = ord(char) / 128.0

        # Add some variance based on length and word count
        embedding[0] = len(text) / 1000.0
        embedding[1] = len(text.split()) / 100.0

        # Normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding

    def add_document(self, content: str, metadata: Optional[Dict] = None) -> str:
        """
        Add a document to the RAG system

        Args:
            content: Document text content
            metadata: Optional metadata (source, author, date, etc.)

        Returns:
            Document ID
        """
        document = Document(content=content, metadata=metadata)
        document.embedding = self.create_embedding(content)
        self.vector_store.add_document(document)

        logger.info(f"Document added: {document.id}")
        return document.id

    def add_documents_from_texts(self, texts: List[str], metadatas: Optional[List[Dict]] = None) -> List[str]:
        """Add multiple documents at once"""
        if metadatas is None:
            metadatas = [{}] * len(texts)

        doc_ids = []
        for text, metadata in zip(texts, metadatas):
            doc_id = self.add_document(text, metadata)
            doc_ids.append(doc_id)

        logger.info(f"Added {len(doc_ids)} documents")
        return doc_ids

    def retrieve(self, query: str, top_k: int = 3) -> List[tuple[Document, float]]:
        """
        Retrieve relevant documents for a query

        Args:
            query: Search query
            top_k: Number of documents to retrieve

        Returns:
            List of (Document, similarity_score) tuples
        """
        logger.info(f"Retrieving documents for query: {query}")

        # Create embedding for query
        query_embedding = self.create_embedding(query)

        # Search vector store
        results = self.vector_store.search(query_embedding, top_k=top_k)

        return results

    def augment_prompt(self, query: str, context_docs: List[tuple[Document, float]]) -> str:
        """
        Augment the query with retrieved context

        Args:
            query: Original query
            context_docs: Retrieved documents with scores

        Returns:
            Augmented prompt with context
        """
        if not context_docs:
            return query

        # Build context from retrieved documents
        context_parts = ["Here is relevant context to help answer the query:\n"]

        for i, (doc, score) in enumerate(context_docs, 1):
            context_parts.append(f"\n--- Context {i} (relevance: {score:.3f}) ---")
            context_parts.append(doc.content)
            if doc.metadata:
                context_parts.append(f"Source: {doc.metadata}")

        context_parts.append("\n--- End of Context ---\n")
        context_parts.append(f"\nQuery: {query}")

        augmented_prompt = "\n".join(context_parts)
        return augmented_prompt

    def query(self, query: str, top_k: int = 3, return_sources: bool = True) -> Dict[str, Any]:
        """
        Full RAG query: Retrieve + Augment + Generate

        Args:
            query: User query
            top_k: Number of documents to retrieve
            return_sources: Whether to return source documents

        Returns:
            Dictionary with response and sources
        """
        logger.info(f"Processing RAG query: {query}")

        # Retrieve relevant documents
        retrieved_docs = self.retrieve(query, top_k=top_k)

        # Augment prompt with context
        augmented_prompt = self.augment_prompt(query, retrieved_docs)

        # In production, this would call an LLM API
        # For demo, we return the augmented prompt
        response = {
            "query": query,
            "augmented_prompt": augmented_prompt,
            "num_sources": len(retrieved_docs),
            "timestamp": datetime.now().isoformat()
        }

        if return_sources:
            response["sources"] = [
                {
                    "content": doc.content,
                    "metadata": doc.metadata,
                    "relevance_score": float(score)
                }
                for doc, score in retrieved_docs
            ]

        # Store in history
        self.query_history.append(response)

        logger.info("RAG query processed successfully")
        return response

    def export_knowledge_base(self, filepath: str):
        """Export all documents to a JSON file"""
        documents_data = [doc.to_dict() for doc in self.vector_store.get_all_documents()]

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(documents_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Knowledge base exported to {filepath}")

    def import_knowledge_base(self, filepath: str):
        """Import documents from a JSON file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            documents_data = json.load(f)

        for doc_data in documents_data:
            self.add_document(
                content=doc_data["content"],
                metadata=doc_data.get("metadata", {})
            )

        logger.info(f"Knowledge base imported from {filepath}")


if __name__ == "__main__":
    # Example usage
    rag = RAGEngine()

    # Add some documents
    documents = [
        "An AI agent is a system that can perceive its environment and take actions to achieve goals.",
        "RAG combines retrieval systems with language models to provide context-aware responses.",
        "Vector embeddings represent text as numerical vectors in high-dimensional space.",
        "The Model Context Protocol (MCP) enables AI agents to interact with external tools and data sources.",
    ]

    rag.add_documents_from_texts(documents)

    # Query the system
    result = rag.query("What is RAG?", top_k=2)
    print(json.dumps(result, indent=2))
