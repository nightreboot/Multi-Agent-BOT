
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
load_dotenv()
from pathlib import Path
from langchain_classic.vectorstores import Chroma
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_community.document_loaders import PyPDFLoader
from langchain_classic.memory import ConversationBufferMemory
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
import os

COLLECTION_NAME = "Question_ans"
PERSIST_DIR = "Chroma_db"

def get_model():
    return ChatMistralAI(api_key = os.getenv("MISTRAL_API_KEY"), model_name= "mistral-small-2603")
def embedding_model():
    embedding = NVIDIAEmbeddings(
       model="nvidia/nv-embedcode-7b-v1",
       api_key=os.getenv("NVIDIA_API_KEY")
       )
    return embedding


def pdf_taker(pdf_uploader : str) -> Chroma:
       user = pdf_uploader.strip()
       path = Path(user)
       Data = PyPDFLoader(path)
       docs = Data.load()

       def chunk_size():
           if len(docs) <= 100:
               return 500
           elif len(docs) <= 500:
               return 1000
           return 1500

       def chunk_overlap():
           if len(docs) <= 100:
               return 50
           elif len(docs) <= 500:
               return 100
           return 150

       splitting = RecursiveCharacterTextSplitter(
           chunk_size=chunk_size(),
           chunk_overlap=chunk_overlap()
       )
       embedding = embedding_model()

       chunking = splitting.split_documents(docs)

       vector_store = Chroma.from_documents(
           embedding=embedding,
           documents=chunking,
           persist_directory=PERSIST_DIR,
           collection_name=COLLECTION_NAME 
       )

       return vector_store

def load_vectordb() -> Chroma:
    embedding = embedding_model()
    return  Chroma(
        embedding_function=embedding,
        persist_directory=PERSIST_DIR,
        collection_name=COLLECTION_NAME
    )

def retrivers(vectors : Chroma, k : int = 5) -> list:
    return vectors.as_retriever(
        search_type = "mmr",
        search_kwargs = {"k" : k}
    )


memory = ConversationBufferMemory(
        return_messages=True
    ) 

def prompting(user : str) -> str:
    llm = get_model()
    vector_store = load_vectordb()
    ret = retrivers(vector_store)

    response = ret.invoke(user)
    context = "\n\n".join(
                r.page_content for r in response
                  )
   
    prompt = ChatPromptTemplate.from_messages([
               ('system',
                '''
                You are an expert document analyst and teacher. The user will send you a PDF document. Your job is to read it thoroughly and explain it perfectly following these rules:

                RULES:
                1. SUMMARY FIRST - Start with a clear 3-5 line summary of what this PDF is about.

                2. MAIN TOPICS - List all the key topics/sections covered in the document with bullet points.
 
                 3. DETAILED EXPLANATION - Explain each important section in simple, easy-to-understand language. Break down complex terms. Use examples where needed.

                4. KEY POINTS - Highlight the most important takeaways in a numbered list.

                5. IMPORTANT TERMS - If there are technical or difficult words, explain them clearly.

                6. CONCLUSION - End with what the reader should understand or do after reading this document.

               STYLE RULES:
               - Use simple and clear language
               - Avoid jargon unless explained
               - Keep explanations structured and logical
               - If the PDF has data or numbers, explain what they mean in plain language
               - If something is unclear in the PDF, mention it honestly

               Now, the user will share a PDF. Read it carefully and follow all the above rules to explain it completely.
               {context}
                '''
                  ),
                  MessagesPlaceholder(variable_name="history"),
                  ('human',
                   '{human}'
                   )
           ])
    
    history = RunnableLambda(lambda x:
                             {
                                 "history": memory.load_memory_variables({})
                                 .get("history", []),
                                 "human" : x['human'],
                                 "context": x["context"]
                             })
    
    chain = RunnablePassthrough() | history | prompt | llm

    response = chain.invoke({
        "context" : context,
        "human" : user
    })

    memory.save_context(
        {"input" : user},
        {"output" : response.content}
    )

    return response.content