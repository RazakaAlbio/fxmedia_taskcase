# FXMedia LLM Engineer Intern – Test Case Submission

---

## Setup

### 1. Get a free Groq API key
Go to [console.groq.com](https://console.groq.com)

### 2. Configure environment
```bash
cp .env.example .env
# Open .env and paste your key:
# GROQ_API_KEY=gsk_your_actual_key_here
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the server
```bash
uvicorn main:app --reload
```

Server runs at `http://localhost:8000`  
Swagger UI (interactive docs): `http://localhost:8000/docs`

---

## Project Files

| File | What it does |
|---|---|
| `main.py` | The FastAPI app. Defines all 3 API endpoints and starts the vector store when the server boots. |
| `llm_client.py` | Handles calls to the Groq LLM API. Includes in-memory caching (same question → no extra API call) and logs every call to `logs/llm_calls.jsonl`. |
| `vector_store.py` | Sets up ChromaDB with 10 sample documents. Converts text to vectors using a local embedding model and handles similarity search. |
| `rag.py` | The RAG pipeline. Searches the vector store for relevant docs, builds a prompt with that context, sends it to the LLM, and returns the result. |
| `models.py` | Defines the request and response shapes for all 3 endpoints using Pydantic. |
| `documents/sample_docs.py` | The 10 sample documents stored in the vector database (topics: ML, LangChain, RAG, Transformers, etc.) |
| `requirements.txt` | Python dependencies. |
| `.env.example` | Template for the `.env` file. Copy this and fill in your API key. |
| `.gitignore` | Excludes `.env`, `__pycache__`, and log files from Git. |

---

## Test Case 1 – LLM API Wrapper

**Endpoint:** `POST /api/ask`

**Request:**
```json
{
  "question": "What is LangChain?"
}
```

**Response:**
```json
{
  "answer": "LangChain is an open-source framework for building multi-turn conversational AI models. It aims to simplify the development of large language models by providing a set of tools and libraries for tasks such as knowledge retrieval, text generation, and conversation management.\n\nLangChain is built on top of the Chain API, which allows developers to create a chain of different AI models, databases, and other tools to create more complex and context-aware conversational applications.\n\nSome key features of LangChain include:\n\n1. **Modular architecture**: LangChain allows developers to compose different AI models, databases, and tools into a single conversational application.\n2. **Knowledge retrieval**: LangChain provides tools for retrieving relevant information from various data sources, such as databases, APIs, and text files.\n3. **Text generation**: LangChain supports text generation using various AI models, including language models and generative models.\n4. **Conversation management**: LangChain provides tools for managing conversational context and state, making it easier to build multi-turn conversations.\n5. **Extensive library**: LangChain has an extensive library of pre-built tools and models that can be used to build conversational applications.\n\nLangChain is designed to be highly customizable and extensible, making it a powerful tool for developers who want to build complex conversational AI applications.\n\nLangChain is built with Python, but it also supports other languages through its API.",
  "model": "llama-3.1-8b-instant",
  "cached": false
}
```

---

## Test Case 2 – Vector Database Integration

**Endpoint:** `POST /api/search`

**Request:**
```json
{
  "query": "What is machine learning?"
}
```

**Response:**
```json
{
  "query": "What is machine learning?",
  "results": [
    {
      "text": "Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. It focuses on developing computer programs that can access data and use it to learn for themselves.",
      "score": 0.8566,
      "metadata": {
        "title": "Introduction to Machine Learning",
        "source": "ml-overview.com",
        "topic": "machine-learning"
      }
    },
    {
      "text": "Fine-tuning is the process of taking a pre-trained language model and continuing to train it on a smaller, domain-specific dataset. This allows the model to adapt to a specific task or domain while retaining the general knowledge gained during pre-training.",
      "score": 0.3092,
      "metadata": {
        "topic": "llm-training",
        "source": "huggingface.co",
        "title": "Fine-Tuning LLMs"
      }
    },
    {
      "text": "Groq is an AI hardware and software company that provides extremely fast inference for large language models. Their Language Processing Unit (LPU) offers significantly lower latency than traditional GPU-based inference, making it popular for real-time AI applications.",
      "score": 0.2828,
      "metadata": {
        "source": "groq.com",
        "title": "Groq AI Platform",
        "topic": "ai-infrastructure"
      }
    }
  ]
}
```

---

## Test Case 3 – Simple RAG Backend

**Endpoint:** `POST /api/rag`

**Request:**
```json
{
  "query": "Who developed LangChain?"
}
```

**Response:**
```json
{
  "query": "Who developed LangChain?",
  "context_used": [
    "LangChain was founded and developed by Harrison Chase, who released the first version in October 2022. It quickly became one of the fastest-growing open-source projects in the AI ecosystem, gaining widespread adoption among LLM developers.",
    "LangChain is an open-source framework designed to simplify the creation of applications using large language models. It provides tools for chaining together different AI components, enabling developers to build complex NLP pipelines with ease.",
    "Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval with language generation. It works by first searching a knowledge base for relevant documents, then using those documents as context when prompting the language model to generate a response."
  ],
  "final_answer": "Harrison Chase developed LangChain."
}
```

---

## Test Case 4 – Concept: Graph RAG (Written Answer)

**What is Graph RAG?**

Graph RAG is a different type of RAG compared to normal RAG. Normal RAG uses a flat vector search it saves documents as text chunks and searches for the most similar chunks. Graph RAG, on the other hand, stores content as entities (people, places, concepts, events) and their relationships in a knowledge graph. This allows the system to understand not just what individual chunks say, but how things are connected to each other.

**How would Neo4j help improve information retrieval and reasoning?**

Neo4j helps because it is a graph database that stores entities as nodes and their relationships as edges. Instead of only finding information by similarity (like standard vector search), Neo4j allows the model to traverse relationships between entities. This enables what is called "multi-hop" reasoning the model can jump from one entity to a related one, then to another, to find information that is spread across multiple connected pieces of data rather than contained in a single text chunk.

**Example of how entities and relationships can enhance context for LLMs**

For example, in normal RAG, if we search "What was FXMedia Singapore's founder's previous job?", it might return the wrong answer or no answer because there is no single chunk that directly answers that question. But with Graph RAG and Neo4j, the model can do multi-hop reasoning it first finds the node for the founder (for example, Hoon Leong Mark Wong), then traverses the relationship edges to find his work history, and then answers "Software Engineer at Sony". This kind of connected reasoning is impossible with standard RAG, which can only find chunks that are textually similar to the query.
