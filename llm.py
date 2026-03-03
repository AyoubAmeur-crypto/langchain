import ollama
import numpy as np
import faiss

# Step 1: Create embeddings for documents
documents = [
    "AI adoption is growing",
    "Data privacy is crucial in AI",
    "LLMs are transforming industries"
]

def get_embedding(text):
    response = ollama.embed(model="llama3.2", input=text)
    return np.array(response.embeddings[0], dtype=np.float32)

# Step 2: Build FAISS vector database
embeddings = np.array([get_embedding(doc) for doc in documents], dtype=np.float32)
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Step 3: Query pipeline with Ollama
def ask_ai(query):
    # Retrieve similar documents
    query_vector = get_embedding(query).reshape(1, -1)
    distances, indices = index.search(query_vector, k=2)
    
    # Get relevant context
    # so faiss determines the closest documents to the query and we use those documents as context for the LLM to generate a response
    context = " ".join([documents[idx] for idx in indices[0]])
    
    # Generate response using Ollama
    prompt = f"Based on this data: {context}\n\nAnswer this question: {query}"
    response = ollama.generate(model="llama3.2", prompt=prompt)
    return response['response']

# Test the pipeline
answer = ask_ai("What is the impact of LLMs in business?")
print("Answer:", answer)

# Step 4: Streaming for large responses (chunks)
def ask_ai_streaming(query):
    query_vector = get_embedding(query).reshape(1, -1)
    distances, indices = index.search(query_vector, k=2)
    context = " ".join([documents[idx] for idx in indices[0]])
    
    prompt = f"Based on this data: {context}\n\nAnswer: {query}"
    
    # Streaming - prints response in chunks as it generates
    response = ollama.generate(
        model="llama3.2",
        prompt=prompt,
        stream=True  # Enable streaming
    )
    
    print("Streaming response:")
    for chunk in response:
        print(chunk['response'], end='', flush=True)  # Print each chunk
    print()

ask_ai_streaming("Summarize AI trends")