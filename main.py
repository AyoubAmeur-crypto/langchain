from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain_core.documents import Document
import time
import asyncio
from functools import partial

app = FastAPI()

# Add CORS middleware to allow requests from Postman and other clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods (GET, POST, etc.)
    allow_headers=["*"],  # Allows all headers
)

documents = [
    "AI adoption is growing",
    "Data privacy is crucial in AI",
    "LLMs are transforming industries"
]

docs = [Document(page_content=doc) for doc in documents]

# Initialize with retries
max_retries = 5
for attempt in range(max_retries):
    try:
        embeddings = OllamaEmbeddings(model="llama3.2")
        vector_store = FAISS.from_documents(docs, embeddings)
        llm = Ollama(model="llama3.2")
        print("✓ Ollama initialized successfully")
        break
    except Exception as e:
        if attempt < max_retries - 1:
            print(f"Waiting for Ollama... ({attempt + 1}/{max_retries})")
            time.sleep(2)
        else:
            raise


class Query(BaseModel):
    question: str


@app.post("/ask")
async def ask_ai(query: Query):
    loop = asyncio.get_event_loop()
    
    # Run blocking operations in thread pool
    results = await loop.run_in_executor(
        None, 
        partial(vector_store.similarity_search, query.question, k=2)
    )
    
    context = " ".join([doc.page_content for doc in results])
    prompt = f"Based on this data: {context}\n\nAnswer this question: {query.question}"
    
    response = await loop.run_in_executor(None, llm.invoke, prompt)
    
    return {"answer": response}


@app.post("/stream")
async def ask_ai_streaming(query: Query):
    loop = asyncio.get_event_loop()
    
    # Run similarity search in thread pool
    results = await loop.run_in_executor(
        None,
        partial(vector_store.similarity_search, query.question, k=2)
    )
    
    context = " ".join([doc.page_content for doc in results])
    prompt = f"Based on this data: {context}\n\nAnswer: {query.question}"
    
    async def generate():
        # Run stream generation in thread pool
        stream = await loop.run_in_executor(None, llm.stream, prompt)
        for chunk in stream:
            yield chunk
    
    return StreamingResponse(generate(), media_type="text/plain")


@app.get("/")
async def root():
    return {"message": "API is running"}


@app.get("/health")
async def health():
    return {"status": "healthy", "ollama": "connected"}