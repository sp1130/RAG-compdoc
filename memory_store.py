from langchain_classic.memory import ConversationBufferWindowMemory

# Store memory per session
memory_store = {}

def get_memory(session_id):

    if session_id not in memory_store:

        memory_store[session_id] = ConversationBufferWindowMemory(
            k=5,
            return_messages=True
        )

    return memory_store[session_id]