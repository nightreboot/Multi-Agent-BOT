from dotenv import load_dotenv
load_dotenv()
from rich import print
from bs4 import BeautifulSoup
from tavily import TavilyClient
from langchain.tools import tool
import os
import requests

tavily_api = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)

@tool
def website_research(input : str) -> str:
    """Search the web for recent and reliable information on a topic . Returns Titles , URLs and snippets."""
    all_research = []
    results = tavily_api.search(
        query=input,
        max_results=5
        )
    for r in results['results']:

       title = r.get('results')
       content = r.get('content')
       url = r.get('url')
    all_research.append(f"title : {title}, content : {content}, url : {url}")
    return "\n\n".join(all_research)

def content_extraction(url : str) -> str:
    """Scrape and return clean text content from a given URL for deeper reading."""
    try:
        response = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)[:3000]
    except Exception as e:
        return f"Could not scrape URL: {str(e)}"
    

