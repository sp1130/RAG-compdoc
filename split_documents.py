from langchain_text_splitters import RecursiveCharacterTextSplitter

from load_documents import load_documents

# Load docs
documents = load_documents("data/docs")

print(f"Documents loaded: {len(documents)}")

# Remove empty documents
filtered_documents = []

for doc in documents:

    if doc.page_content and doc.page_content.strip():

        filtered_documents.append(doc)

print(f"Valid documents: {len(filtered_documents)}")

if len(filtered_documents) == 0:

    print("No valid text found in documents.")

    exit()

# Create splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

# Split
chunks = text_splitter.split_documents(filtered_documents)

print(f"Total chunks created: {len(chunks)}")

if len(chunks) == 0:

    print("No chunks created.")

    exit()

# Add metadata
for i, chunk in enumerate(chunks):

    chunk.metadata["chunk_index"] = i

    chunk.metadata["source"] = chunk.metadata.get("source", "unknown")

    chunk.metadata["page"] = chunk.metadata.get("page", 0)

print("\nChunk Preview:\n")

print(chunks[0].page_content[:1000])

print("\nMetadata:\n")

print(chunks[0].metadata)