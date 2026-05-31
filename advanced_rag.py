from langchain_chroma import Chroma

from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_ollama import ChatOllama

from langchain_classic.chains import ConversationalRetrievalChain

from langchain_chroma import Chroma

from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_ollama import ChatOllama

from langchain_classic.chains import ConversationalRetrievalChain

from langchain_classic.memory import ConversationBufferWindowMemory
# -----------------------------
# Load Embedding Model
# -----------------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -----------------------------
# Load Vector Database
# -----------------------------

vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embedding_model
)

# -----------------------------
# Retriever (MMR)
# -----------------------------

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10
    }
)

# -----------------------------
# Ollama LLM
# -----------------------------

llm = ChatOllama(
    model="llama3",
    temperature=0
)

# -----------------------------
# Memory
# -----------------------------

memory = ConversationBufferWindowMemory(
    k=5,
    memory_key="chat_history",
    return_messages=True,
    output_key="answer"
)

# -----------------------------
# RAG Chain
# -----------------------------

qa_chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    memory=memory,
    return_source_documents=True
)

# -----------------------------
# Chat Loop
# -----------------------------

print("\nAdvanced RAG Chatbot Ready!")
print("Type 'exit' to quit.\n")

while True:

    question = input("You: ")

    if question.lower() == "exit":
        break

    result = qa_chain.invoke(
        {"question": question}
    )

    print("\nAI:\n")

    print(result["answer"])

    print("\nSources:")

    unique_sources = set()

    for doc in result["source_documents"]:

        source = doc.metadata.get("source", "Unknown")

        unique_sources.add(source)

    for src in unique_sources:

        print(f"- {src}")

    print("\n" + "=" * 60 + "\n")