from langchain_chroma import Chroma

from langchain_community.embeddings import HuggingFaceEmbeddings

# Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load existing vector DB
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embedding_model
)

# Ask question
query = "What is Bash?"

results = vectorstore.similarity_search(query, k=3)

print("\nTop Results:\n")

for i, result in enumerate(results):

    print("=" * 50)

    print(f"Result {i+1}")

    print("\nContent:\n")

    print(result.page_content[:1000])

    print("\nMetadata:\n")

    print(result.metadata)