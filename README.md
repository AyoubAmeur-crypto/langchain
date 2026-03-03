# Advanced AI Agent API

**Author:** Ayoub Ameur  
[LinkedIn: Ayoub Ameur](https://www.linkedin.com/in/ayoub-ameur-772a70362)

## Overview
This project provides a FastAPI-based backend for an advanced AI assistant specializing in artificial intelligence, machine learning, and data privacy. It leverages LangChain, Ollama LLM, and FAISS vector search to deliver context-aware, few-shot prompted answers to user questions.

## Features
- **Contextual Q&A:** Answers are grounded in a knowledge base and enhanced with few-shot learning examples.
- **Streaming Responses:** Supports both standard and streaming API endpoints for flexible client integration.
- **CORS Enabled:** Ready for cross-origin requests from any frontend.
- **Health Check:** Simple endpoint to verify API and LLM connectivity.

## Endpoints
- `POST /ask` — Standard Q&A with few-shot examples.
- `POST /stream` — Streaming Q&A responses.
- `GET /health` — Health check for API and Ollama connection.
- `GET /` — API info and available endpoints.

## How It Works
1. **Vector Store:** Documents are embedded using Ollama and stored in FAISS for similarity search.
2. **Prompting:** Few-shot examples and a system message guide the LLM's response style and accuracy.
3. **LLM Inference:** Ollama LLM generates answers based on the retrieved context and user question.

## Setup Instructions
1. **Clone the repository** and navigate to the project directory.
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Start Ollama** (ensure the model `llama3.2` is available and running).
4. **Run the API server:**
   ```bash
   uvicorn advancedAgent:app --reload
   ```

## Requirements
- Python 3.8+
- Ollama (with `llama3.2` model)
- FAISS
- FastAPI
- LangChain

## Customization
- Add or modify documents in the `documents` list to expand the knowledge base.
- Adjust few-shot examples in `FEW_SHOT_EXAMPLES` for different response styles or domains.

## Author
Ayoub Ameur  
[LinkedIn Profile](https://www.linkedin.com/in/ayoub-ameur-772a70362)

---
*For questions or collaboration, feel free to connect on LinkedIn.*
