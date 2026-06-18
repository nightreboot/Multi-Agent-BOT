from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import asyncio
import os
import shutil
import tempfile
from typing import Optional

from core.deep_content import website_research, content_extraction
from core.agent import search_agent, reader_agent, chain1, chain2
from core.model_response import model_response
from core.pdf import pdf_taker, prompting as pdf_prompting
from core.web_url import vector_set, main as web_url_main

app = FastAPI(title="AI Research Hub", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
class ChatRequest(BaseModel):
    query: str

class ResearchRequest(BaseModel):
    topic: str

class WebURLRequest(BaseModel):
    url: str
    query: str

class URLLoadRequest(BaseModel):
    url: str

class PDFQueryRequest(BaseModel):
    query: str

@app.post("/api/chat")
async def chat(req: ChatRequest):
    try:
        response = await asyncio.to_thread(model_response, req.query)
        return {"response": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/research")
async def run_research(req: ResearchRequest):
    try:
        data = {}

        search_result = await asyncio.to_thread(
            lambda: search_agent().invoke({
                "messages": [("user", f"Find recent, reliable and detailed information about: {req.topic}")]
            })
        )
        data["search"] = search_result["messages"][-1].content

        reader_result = await asyncio.to_thread(
            lambda: reader_agent().invoke({
                "messages": [("user",
                    f"Based on the following search results about '{req.topic}', "
                    f"pick the most relevant URL and scrape it for deeper content.\n\n"
                    f"Search Results:\n{data['search'][:800]}"
                )]
            })
        )
        data["deep_result"] = reader_result["messages"][-1].content

        data["response"] = await asyncio.to_thread(
            chain1.invoke, {"topic": req.topic, "research": data["deep_result"]}
        )

        data["report"] = await asyncio.to_thread(
            chain2.invoke, {"report": data["response"]}
        )

        return {
            "search_summary": data["search"],
            "deep_content": data["deep_result"],
            "report": data["response"],
            "critique": data["report"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/web-search")
async def web_search(req: ChatRequest):
    try:
        result = await asyncio.to_thread(website_research.invoke, req.query)
        return {"result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/url/load")
async def load_url(req: URLLoadRequest):
    try:
        await asyncio.to_thread(vector_set, req.url)
        return {"status": "URL loaded and indexed successfully", "url": req.url}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/url/query")
async def query_url(req: WebURLRequest):
    try:
        result = await asyncio.to_thread(web_url_main, req.query, req.url)
        return {"response": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/pdf/upload")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        suffix = os.path.splitext(file.filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        await asyncio.to_thread(pdf_taker, tmp_path)
        os.unlink(tmp_path)

        return {"status": "PDF uploaded and indexed successfully", "filename": file.filename}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/pdf/query")
async def query_pdf(req: PDFQueryRequest):
    try:
        result = await asyncio.to_thread(pdf_prompting, req.query)
        return {"response": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

class ScrapeRequest(BaseModel):
    url: str

@app.post("/api/scrape")
async def scrape(req: ScrapeRequest):
    try:
        result = await asyncio.to_thread(content_extraction.invoke, req.url)
        return {"content": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
def health():
    return {"status": "ok"}