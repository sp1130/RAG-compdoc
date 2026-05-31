from langchain_chroma import Chroma

from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_ollama import ChatOllama

from langchain_classic.memory import ConversationBufferWindowMemory

from langchain_core.prompts import ChatPromptTemplate

# -----------------------------------
# Embedding Model
# -----------------------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -----------------------------------
# Load ChromaDB
# -----------------------------------

vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embedding_model
)

# -----------------------------------
# Retriever (MMR + Threshold)
# -----------------------------------

retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "k": 4,
        "score_threshold": 0.5
    }
)

# -----------------------------------
# Ollama LLM
# -----------------------------------

llm = ChatOllama(
    model="llama3",
    temperature=0
)

# -----------------------------------
# Memory
# -----------------------------------

memory = ConversationBufferWindowMemory(
    k=5,
    return_messages=True
)

# -----------------------------------
# Prompt
# -----------------------------------

prompt = ChatPromptTemplate.from_template("""
You are a helpful AI assistant.

Answer ONLY using the provided context.

Rules:
1. Do NOT make up information.
2. If the answer is not in the context, say:
   "I could not find that information in the documents."
3. Always cite the source document names.
4. Keep answers concise and factual.

Context:
{context}

Question:
{question}

Answer:
""")

# -----------------------------------
# Chat Loop
# -----------------------------------

print("\nFinal RAG Chatbot Ready!")
print("Type 'exit' to quit.\n")

chat_history = []

while True:

    question = input("You: ")

    if question.lower() == "exit":
        break

    # Retrieve docs
    docs = retriever.invoke(question)

    # Build context
    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    # Get sources
    sources = set()

    for doc in docs:

        source = doc.metadata.get("source", "Unknown")

        sources.add(source)

    # Format prompt
    messages = prompt.format_messages(
        context=context,
        question=question
    )

    # Generate response
    response = llm.invoke(messages)

    print("\nAI:\n")

    print(response.content)

    print("\nSources:")

    for src in sources:

        print(f"- {src}")

    print("\n" + "=" * 60 + "\n")