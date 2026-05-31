import os

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    UnstructuredMarkdownLoader
)

def load_documents(folder_path):

    documents = []

    for file in os.listdir(folder_path):

        file_path = os.path.join(folder_path, file)

        # PDF
        if file.endswith(".pdf"):

            loader = PyPDFLoader(file_path)

        # Word
        elif file.endswith(".docx"):

            loader = Docx2txtLoader(file_path)

        # Text
        elif file.endswith(".txt"):

            loader = TextLoader(file_path, encoding="utf-8")

        # Markdown
        elif file.endswith(".md"):

            loader = UnstructuredMarkdownLoader(file_path)

        else:
            print(f"Skipped unsupported file: {file}")
            continue

        docs = loader.load()

        documents.extend(docs)

    return documents


if __name__ == "__main__":

    docs = load_documents("data/docs")

    print(f"Loaded {len(docs)} documents")

    print("\nPreview:\n")

    print(docs[0].page_content[:1000])