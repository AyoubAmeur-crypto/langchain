from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
import time
import asyncio
from functools import partial

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

documents = [
    "AI adoption is growing",
    "Data privacy is crucial in AI",
    "LLMs are transforming industries"
]

docs = [Document(page_content=doc) for doc in documents]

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


SYSTEM_MESSAGE = """You are an expert AI assistant specializing in artificial intelligence, machine learning, and data privacy.

Your role:
- Provide accurate, concise, and helpful answers
- Use the provided context to ground your responses
- If the context doesn't contain relevant information, say so politely
- Be professional and clear in your communication
- Focus on technical accuracy while remaining accessible

Response style:
- Keep answers concise (2-3 sentences for simple questions)
- Use bullet points for complex explanations
- Cite specific information from the context when available
"""


# Few-shot examples - teach the AI how to respond
FEW_SHOT_EXAMPLES = [
    {
        "context": "Machine learning models require large datasets for training",
        "question": "How much data do I need for ML?",
        "answer": "Based on the context, machine learning models require large datasets for training. The exact amount depends on your problem complexity, but generally, thousands to millions of examples are needed for robust models."
    },
    {
        "context": "Data privacy is crucial in AI development",
        "question": "Why should I care about privacy in AI?",
        "answer": "According to the knowledge base, data privacy is crucial in AI development. This is important because AI systems often process sensitive personal information, and improper handling can lead to privacy breaches, regulatory violations, and loss of user trust."
    },
    {
        "context": "Neural networks mimic the human brain structure",
        "question": "What are neural networks?",
        "answer": "The context indicates that neural networks mimic the human brain structure. They are computational models composed of interconnected nodes (neurons) that process information in layers, learning patterns from data to make predictions or decisions."
    }
]


def build_few_shot_prompt():
    """Creates a few-shot prompt template with examples"""
    
    # Template for each example
    example_prompt = ChatPromptTemplate.from_messages([
        ("human", "Context: {context}\nQuestion: {question}"),
        ("ai", "{answer}")
    ])
    
    # Few-shot prompt with examples
    few_shot_prompt = FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt,
        examples=FEW_SHOT_EXAMPLES,
    )
    
    # Final prompt template
    final_prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_MESSAGE),
        few_shot_prompt,
        ("human", "Context: {context}\nQuestion: {question}")
    ])
    
    return final_prompt


# Create the prompt template
prompt_template = build_few_shot_prompt()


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
    
    # Format the prompt with few-shot examples
    formatted_prompt = prompt_template.format_messages(
        context=context,
        question=query.question
    )
    
    # Convert messages to string for Ollama
    prompt_text = "\n\n".join([msg.content for msg in formatted_prompt])
    
    response = await loop.run_in_executor(None, llm.invoke, prompt_text)
    
    return {
        "answer": response,
        "context": context,
        "prompt_type": "few-shot with system message"
    }




@app.post("/stream")
async def ask_ai_streaming(query: Query):
    loop = asyncio.get_event_loop()
    
    results = await loop.run_in_executor(
        None,
        partial(vector_store.similarity_search, query.question, k=2)
    )
    
    context = " ".join([doc.page_content for doc in results])
    
    # Format with few-shot prompt
    formatted_prompt = prompt_template.format_messages(
        context=context,
        question=query.question
    )
    prompt_text = "\n\n".join([msg.content for msg in formatted_prompt])
    
    async def generate():
        stream = await loop.run_in_executor(None, llm.stream, prompt_text)
        for chunk in stream:
            yield chunk
    
    return StreamingResponse(generate(), media_type="text/plain")


@app.get("/")
async def root():
    return {
        "message": "API is running",
        "endpoints": {
            "/ask": "Standard question with few-shot examples",
            "/stream": "Streaming response with few-shot examples",
            "/health": "Check API and Ollama health"
        }
    }



@app.get("/health")
async def health():
    return {"status": "healthy", "ollama": "connected"}