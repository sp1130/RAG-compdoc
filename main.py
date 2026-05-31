import os
import uuid

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi.responses import StreamingResponse

from app.rag import retriever, llm, prompt
from app.memory_store import get_memory
from app.ingest import ingest_document

# -----------------------------
# APP
# -----------------------------
app = FastAPI(title="RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# REQUEST MODEL
# -----------------------------
class ChatRequest(BaseModel):
    question: str
    session_id: str | None = None


# -----------------------------
# HEALTH CHECK (IMPORTANT)
# -----------------------------
@app.get("/")
def home():
    return {"status": "RAG API running 🚀"}


# -----------------------------
# CHAT API (ROBUST)
# -----------------------------
@app.post("/chat")
async def chat(request: ChatRequest):

    try:
        session_id = request.session_id or str(uuid.uuid4())
        memory = get_memory(session_id)

        docs = retriever.invoke(request.question)

        if not docs:
            return {
                "answer": "No relevant documents found. Please upload documents using /ingest.",
                "sources": [],
                "session_id": session_id
            }

        context = "\n\n".join(
            getattr(doc, "page_content", "") for doc in docs
        )

        sources = list(set(
            doc.metadata.get("source", "Unknown") for doc in docs
        ))

        messages = prompt.format_messages(
            context=context,
            question=request.question
        )

        response = llm.invoke(messages)

        answer = getattr(response, "content", None)
        if not answer:
            answer = "No response from model."

        # memory save
        memory.chat_memory.add_user_message(request.question)
        memory.chat_memory.add_ai_message(answer)

        return {
            "answer": answer,
            "sources": sources,
            "session_id": session_id
        }

    except Exception as e:
        return {
            "answer": f"Backend error: {str(e)}",
            "sources": [],
            "session_id": None
        }


# -----------------------------
# STREAM API (IMPROVED)
# -----------------------------
@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):

    try:
        docs = retriever.invoke(request.question)

        if not docs:
            return StreamingResponse(
                iter(["No documents found. Please upload first."]),
                media_type="text/plain"
            )

        context = "\n\n".join(
            getattr(doc, "page_content", "") for doc in docs
        )

        messages = prompt.format_messages(
            context=context,
            question=request.question
        )

        response = llm.invoke(messages)

        text = getattr(response, "content", "")
        if not text:
            text = "No response from model."

        async def stream_generator():
            # smoother streaming than word split
            for chunk in text.split(" "):
                yield chunk + " "

        return StreamingResponse(
            stream_generator(),
            media_type="text/plain"
        )

    except Exception as e:

        async def error_stream():
            yield f"Streaming error: {str(e)}"

        return StreamingResponse(
            error_stream(),
            media_type="text/plain"
        )


# -----------------------------
# INGEST API (UNCHANGED BUT SAFE)
# -----------------------------
@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):

    try:
        os.makedirs("uploads", exist_ok=True)

        file_path = os.path.join("uploads", file.filename)

        with open(file_path, "wb") as f:
            f.write(await file.read())

        chunks_added = ingest_document(file_path)

        return {
            "message": "Document ingested successfully",
            "chunks_added": chunks_added
        }

    except Exception as e:
        return {
            "message": "Ingest failed",
            "error": str(e)
        }