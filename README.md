# Local Web RAG

A hybrid local AI research assistant that combines web search capabilities with Retrieval-Augmented Generation (RAG) using local language models.

## Overview

**Local Web RAG** is an intelligent research assistant that leverages:
- **Local LLMs** via Ollama for privacy-preserving inference
- **Vector Embeddings** using Sentence Transformers for semantic search
- **Web Search** integration via Tavily for real-time information retrieval
- **Vector Database** (ChromaDB) for efficient knowledge storage and retrieval
- **FastAPI** backend for scalable REST API endpoints

This tool enables you to conduct research with the benefits of both local computation and web-sourced information, without relying on cloud-based language models.

## Features

- 🔍 **Web Search Integration** - Real-time web search using Tavily API
- 🧠 **Local Language Models** - Run LLMs locally via Ollama
- 📚 **RAG Pipeline** - Retrieve relevant context from vector database before generation
- 🔐 **Privacy-First** - All data processing can happen locally
- 🚀 **FastAPI Backend** - RESTful API for easy integration
- 🎯 **Research Tools** - Specialized providers for web research and knowledge retrieval
- 💾 **ChromaDB Integration** - Persistent vector storage with semantic search

## Project Structure

```
app/
├── api/                 # FastAPI endpoints and route handlers
├── config.py           # Configuration management
├── knowledge/          # Knowledge management and storage
│   ├── vector_stores/  # Vector database integrations (ChromaDB)
│   └── exceptions.py   # Custom exceptions
├── llm/                # Language model integrations
├── orchestration/      # Orchestration logic and workflows
└── research/           # Research tools and utilities
    ├── interfaces/     # Abstract interfaces for providers
    ├── providers/      # Search and research providers
    └── schemas/        # Data models and schemas
```

## Requirements

- Python 3.13+
- Ollama (for local LLM inference)
- Tavily API key (for web search)

### Key Dependencies

- **FastAPI/Uvicorn** - Web framework and server
- **ChromaDB** - Vector database for RAG
- **Sentence Transformers** - Text embedding models
- **Ollama** - Local LLM runtime
- **Tavily** - Web search API
- **Pydantic** - Data validation
- **LLM-related**: transformers, torch, scikit-learn
- **Data processing**: pandas, duckdb, numpy
- **Web**: httpx, requests
- **Parsing**: trafilatura, lxml, beautifulsoup (via jusText)

## Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd local-web-rag
   ```

2. **Create a virtual environment**
   ```bash
   python3.13 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

5. **Install and start Ollama**
   - Download Ollama from [ollama.ai](https://ollama.ai)
   - Start the Ollama service
   - Pull a model: `ollama pull mistral` (or your preferred model)

## Configuration

Create a `.env` file based on `.env.example` with the following variables:

```env
# Ollama Configuration
OLLAMA_BASE_URL=http://localhost:11434

# Tavily Web Search
TAVILY_API_KEY=your_tavily_api_key

# Vector Database
CHROMA_PATH=./data/chroma

# FastAPI
HOST=0.0.0.0
PORT=8000
```

## Usage

### Starting the Application

```bash
python -m uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`

### API Documentation

Once running, visit:
- **Interactive Docs**: `http://localhost:8000/docs` (Swagger UI)
- **ReDoc**: `http://localhost:8000/redoc`

### Example Endpoints

#### Research Query
```bash
curl -X POST http://localhost:8000/api/research \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the latest developments in AI?", "use_web_search": true}'
```

#### Vector Database Operations
- Add documents to knowledge base
- Semantic search over stored documents
- Retrieve context for RAG

## Architecture

### Research Pipeline

1. **Query Input** - User provides a research query
2. **Web Search** (optional) - Fetch real-time information from Tavily
3. **Vector Retrieval** - Search ChromaDB for relevant documents
4. **Context Assembly** - Combine web results and vector search results
5. **LLM Generation** - Generate response using Ollama with retrieved context
6. **Response** - Return structured result with sources

### Component Interaction

```
User Query
    ↓
[Research Orchestration]
    ├→ [Web Search Provider] → Tavily API
    └→ [Vector Store] → ChromaDB
         ↓
    [LLM Integration] → Ollama
         ↓
    [Response]
```

## Development

### Running Tests

```bash
pytest tests/
```

### Code Structure

- **Interfaces** (`app/research/interfaces/`) - Define contracts for providers
- **Providers** (`app/research/providers/`) - Implement specific search/retrieval strategies
- **Schemas** (`app/research/schemas/`) - Define data models
- **Vector Stores** (`app/knowledge/vector_stores/`) - Abstract vector database layer

### Adding a New Research Provider

1. Create a new class in `app/research/providers/`
2. Implement the `SearchProvider` interface
3. Register in the orchestration layer

## Contributing

1. Create a feature branch
2. Make your changes
3. Test thoroughly
4. Submit a pull request

## Troubleshooting

### Ollama Connection Issues
- Ensure Ollama service is running: `ollama serve`
- Verify `OLLAMA_BASE_URL` in `.env` matches your Ollama instance

### Web Search Not Working
- Verify `TAVILY_API_KEY` is set correctly
- Check Tavily API quota and rate limits

### Vector Database Issues
- Ensure write permissions for `CHROMA_PATH` directory
- Clear ChromaDB cache if schema changes: `rm -rf ./data/chroma`

## Performance Considerations

- **Local LLM Inference**: Speed depends on model size and hardware (GPU recommended)
- **Vector Embeddings**: Sentence Transformers are fast (~100ms for typical documents)
- **Web Search**: Tavily API responses typically < 2 seconds
- **Concurrency**: FastAPI handles multiple concurrent requests efficiently

## Security & Privacy

- Local model inference keeps data on-device
- Web search results are retrieved via Tavily (review their privacy policy)
- API endpoints should be protected in production (authentication, HTTPS)
- Never commit `.env` with real API keys to version control

## Future Enhancements

- [ ] Multi-model LLM support
- [ ] Advanced filtering and ranking for search results
- [ ] Caching layer for frequent queries
- [ ] Conversation memory and context management
- [ ] Fine-tuning pipeline for domain-specific models
- [ ] Metrics and observability dashboards
- [ ] GraphQL API option

## License

[Add your license here]

## Support

For issues, questions, or suggestions, please open an issue on GitHub.

---

**Happy Researching! 🚀**
