from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain_core.documents import Document

# Step 1: Create documents
documents = [
    "AI adoption is growing",
    "Data privacy is crucial in AI",
    "LLMs are transforming industries"
]

# Convert to LangChain Document objects
docs = [Document(page_content=doc) for doc in documents]

# Step 2: Initialize Ollama embeddings and create vector store
embeddings = OllamaEmbeddings(model="llama3.2")
vector_store = FAISS.from_documents(docs, embeddings)

# Step 3: Simple question answering function
def ask_ai(query):
    # Get similar documents (k=2 means get 2 closest documents)
    results = vector_store.similarity_search(query, k=2)
    
    # Combine the documents into one context
    context = " ".join([doc.page_content for doc in results])
    
    # Create LLM and generate response
    llm = Ollama(model="llama3.2")
    prompt = f"Based on this data: {context}\n\nAnswer this question: {query}"
    response = llm.invoke(prompt)
    
    return response

# Test it
answer = ask_ai("What is the impact of LLMs in business?")
print("Answer:", answer)

# Step 4: Streaming version (simpler)
def ask_ai_streaming(query):
    # Get similar documents
    results = vector_store.similarity_search(query, k=2)
    context = " ".join([doc.page_content for doc in results])
    
    # Create LLM with streaming
    llm = Ollama(model="llama3.2")
    prompt = f"Based on this data: {context}\n\nAnswer: {query}"
    
    # Stream the response
    print("Streaming response:")
    for chunk in llm.stream(prompt):
        print(chunk, end='', flush=True)
    print()

# Test streaming
ask_ai_streaming("Summarize AI trends")
