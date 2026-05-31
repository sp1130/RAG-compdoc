from langchain_chroma import Chroma

from langchain_ollama import OllamaEmbeddings

from split_documents import chunks

embedding_model = OllamaEmbeddings(
    model="nomic-embed-text"
)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="./chroma_db"
)

print("ChromaDB created successfully.")