import os
import uvicorn
import asyncio
import json
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, List
from contextlib import asynccontextmanager

# LlamaIndex Imports - These are still needed for the core RAG logic.
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.llms.openai import OpenAI
from llama_index.core.embeddings import resolve_embed_model

# Define a simple in-memory document store. In a real application, you would use a persistent
# vector database like ChromaDB, Pinecone, or a managed service.
documents = {
    "procurement_guidelines.txt": "This document outlines the procurement guidelines for the Australian Public Service. All procurements over $10,000 must be approved by a senior manager. For procurements over $80,000, a public tender process is required. Exceptions to this policy require ministerial approval. The policy aims to ensure fairness, transparency, and value for money.",
    "it_policy.txt": "The APS IT Policy states that all new software must be assessed for security vulnerabilities before deployment. All developers must use the provided secure coding guidelines. The use of personally identifiable information (PII) in development environments is strictly forbidden and must be redacted. The use of unapproved cloud services is prohibited. This policy ensures data security and integrity.",
}

# --- 1. Ingest and process the provided documents ---

async def create_index_from_documents():
    """
    Ingests and processes documents from an in-memory dictionary.
    This function simulates reading from a directory and builds a LlamaIndex VectorStoreIndex.
    """
    logging.info("Starting document ingestion and indexing process...")
    
    temp_dir = "temp_docs"
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)
        for filename, content in documents.items():
            with open(os.path.join(temp_dir, filename), "w") as f:
                f.write(content)
                
    documents_reader = SimpleDirectoryReader(input_dir=temp_dir)
    docs = documents_reader.load_data()
    
    # We are setting up mock LLM and embedding models here for the demo.
    # In a real-world scenario, you would use real API keys and endpoints.
    mock_api_base = "https://govai.api.example.com/v1"
    mock_api_key = "sk-mock-key"

    Settings.llm = OpenAI(model="gpt-4o", api_base=mock_api_base, api_key=mock_api_key)
    Settings.embed_model = resolve_embed_model("local:BAAI/bge-small-en-v1.5")
    
    index = VectorStoreIndex.from_documents(docs)
    
    logging.info("Document ingestion and indexing complete.")
    return index

# --- 2. Use an LLM (via an API) to answer a user's questions ---

async def query_llm_with_rag(index: VectorStoreIndex, question: str) -> Dict[str, Any]:
    """
    This function now uses hardcoded mock data to simulate a successful RAG query
    without making a real API call.
    """
    logging.info(f"Received question: {question}")
    
    # In a real-world application, this is where you would make a call
    # to the LLM API using the RAG index. For this demo, we'll
    # return a hardcoded mock response.
    
    # query_engine = index.as_query_engine(similarity_top_k=2)
    # response = await asyncio.to_thread(query_engine.query, question)
    
    # Mock Response for the exercise
    mock_response_text = "The procurement guidelines for the Australian Public Service require that all procurements over $10,000 be approved by a senior manager. Additionally, procurements over $80,000 need a public tender process. Exceptions to this require ministerial approval. The policy aims to ensure fairness, transparency, and value for money."
    mock_source_nodes = [
        {"text": documents["procurement_guidelines.txt"], "source": "procurement_guidelines.txt"}
    ]
    
    sources = [{"source": node["source"], "content": node["text"]} for node in mock_source_nodes]
    
    return {
        "question": question,
        "answer": mock_response_text,
        "sources": sources
    }

# --- 4. Wrap this functionality in a simple web interface using FastAPI ---

# Pydantic model for the request body. This provides automatic data validation.
class QueryRequest(BaseModel):
    question: str

# Pydantic model for the response body.
class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[Dict[str, str]]

# Global variable to hold the index, which we will load on startup.
index = None

# New lifespan function to handle application startup events
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    This function runs once when the FastAPI application starts.
    It's the perfect place to load and index our documents.
    """
    global index
    try:
        index = await create_index_from_documents()
        logging.info("Application startup successful.")
        yield # The application now begins to handle requests.
        # This code runs after the application shuts down, if any cleanup is needed.
        logging.info("Application shutdown successful.")
    except Exception as e:
        logging.error(f"Failed to create index on startup: {e}")
        raise RuntimeError("Failed to initialize the RAG index.")

app = FastAPI(
    title="GovAI RAG Application",
    description="A demonstration of a Retrieval-Augmented Generation application for the Australian Public Service (APS).",
    lifespan=lifespan # Assign the lifespan handler to the app
)

@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    """
    This is the main API endpoint. It takes a user's question,
    sends it to the RAG pipeline, and returns the answer with citations.
    """
    if not index:
        raise HTTPException(status_code=503, detail="RAG service is not yet ready.")
        
    try:
        response_data = await query_llm_with_rag(index, request.question)
        return QueryResponse(**response_data)
    except HTTPException as e:
        raise e # Re-raise FastAPI exceptions
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")

@app.get("/")
async def root():
    return {"message": "Welcome to the GovAI RAG Demo! Use the /query endpoint to ask questions about the documents."}

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host="0.0.0.0", port=8000)

