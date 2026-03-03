import ollama
import numpy as np
import faiss

def get_embedding(text):
    response = ollama.embed(
        model="llama3.2",  # or your model name
        input=text #the input text to be embedded
    )
    return np.array(response.embeddings[0]) #convert the embedding to a numpy array




documents = [
    "FAISS is great for vector search!",
    "Machine learning requires embeddings",
    "Vector databases enable RAG"
]

# Create embeddings for all documents
embeddings = np.array([get_embedding(doc) for doc in documents], dtype=np.float32)

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)  # we specify the dimension of the vectors
# we do indexing to make the search faster, we add the embeddings to the index
index.add(embeddings)

# for testing we haeve a query
query = "What is FAISS used for?"
# we get the embedding for the query
query_vector = np.array(get_embedding(query),dtype=np.float32).reshape(1, -1)  # Add reshape(1, -1) to make it 2D
# we search for the nearest neighbors in the index
k = 10 # number of how many closest documents we want to retrieve
distances, indices = index.search(query_vector, k)
print("Distances:", distances[0]) # the closest distance to the querry are those distances, the smaller the distance the closer the document is to the query
print("Indices:", indices[0]) #close documents to the query found on thsi index