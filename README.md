# 🔬 AI Research Hub

A full-stack multi-agent research platform built with FastAPI + vanilla HTML/CSS/JS.

---

## 🗂 Project Structure

```
ai_research_app/
├── backend/
│   ├── main.py            ← FastAPI app (all endpoints)
│   ├── agent.py           ← LangGraph search + reader agents, report chains
│   ├── deep_content.py    ← Tavily search tool + BeautifulSoup scraper tool
│   ├── model_response.py  ← Conversational chat with memory
│   ├── pdf.py             ← PDF loader → Chroma vectorstore + RAG Q&A
│   ├── web_url.py         ← WebBaseLoader → Chroma vectorstore + RAG Q&A
│   ├── requirements.txt
│   └── .env               ← Your API keys go here
├── frontend/
│   └── index.html         ← Full UI (HTML + CSS + JS, no framework needed)
└── start.sh               ← One-command startup
```

---

## ⚡ Quick Start

### 1. Set your API keys

Edit `backend/.env`:

```env
MISTRAL_API_KEY="your_key"
NVIDIA_API_KEY="your_key"
TAVILY_API_KEY="your_key"
```

### 2. Start the backend

```bash
chmod +x start.sh
./start.sh
```

Or manually:

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

### 3. Open the frontend

Open `frontend/index.html` in your browser.  
*(No web server needed — it connects directly to the FastAPI backend.)*

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/chat` | General chat with memory |
| POST | `/api/research` | Full multi-agent research pipeline |
| POST | `/api/web-search` | Quick Tavily web search |
| POST | `/api/url/load` | Load & index a URL into ChromaDB |
| POST | `/api/url/query` | Q&A over loaded URL |
| POST | `/api/pdf/upload` | Upload & index a PDF into ChromaDB |
| POST | `/api/pdf/query` | Q&A over uploaded PDF |
| POST | `/api/scrape` | Scrape clean text from any URL |
| GET  | `/api/health` | Health check |

Interactive docs: **http://localhost:8000/docs**

---

## 🤖 Features

| Feature | Description |
|---------|-------------|
| 💬 **General Chat** | Conversational AI with rolling memory (last 20 turns) |
| 🔭 **Deep Research** | 4-step pipeline: search → extract → report → critique |
| 📄 **PDF Analyst** | Upload any PDF, ask questions, get structured analysis |
| 🌐 **Web URL Reader** | Load any webpage into vector memory, ask questions |
| 🔍 **Web Search** | Real-time Tavily search with snippets |
| 🕷️ **URL Scraper** | Extract clean text from any public URL |

---

## 🐛 Fixes Applied vs Original Code

| File | Fix |
|------|-----|
| `deep_content.py` | Fixed `title` field (`r.get('title')` not `'results'`); moved append inside loop; added `@tool` to `content_extraction` |
| `agent.py` | Replaced `langchain.agents.create_agent` (doesn't exist) with `langgraph.prebuilt.create_react_agent`; fixed model name |
| `model_response.py` | Replaced `langchain_classic` (non-existent) with native LangChain message history |
| `pdf.py` | Replaced `langchain_classic` with `langchain-chroma`; fixed NVIDIA key passing |
| `web_url.py` | Same `langchain_classic` fix; same Chroma fix |
| `agent_pipeline.py` | Fixed f-string syntax error (`"=="*50`) |

---

## 🔑 API Keys Needed

- **Mistral API** — https://console.mistral.ai
- **NVIDIA AI Endpoints** — https://build.nvidia.com (free tier available)
- **Tavily** — https://tavily.com (free tier: 1000 req/month)