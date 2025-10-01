from flask import Flask, render_template, request
from dotenv import load_dotenv
import os

from src.helper import download_hugging_face_embeddings
from langchain_pinecone import PineconeVectorStore
from langchain_openai import ChatOpenAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from src.prompt import *

app = Flask(__name__)
load_dotenv()

# --- env checks ---
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not PINECONE_API_KEY:
    raise RuntimeError("PINECONE_API_KEY not set")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY not set")

# make pinecone/openai SDKs happy if they read from env at runtime
os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

# --- vector store config ---
INDEX_NAME = "errors-chatbot"
NAMESPACE = "csv"  # <- must match the namespace you used when upserting

embeddings = download_hugging_face_embeddings()

docsearch = PineconeVectorStore.from_existing_index(
    index_name=INDEX_NAME,
    embedding=embeddings,
    namespace=NAMESPACE,  # <- important
)

retriever = docsearch.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)

# --- LLM & prompt ---
chat_model = ChatOpenAI(model="gpt-4o", temperature=0)


prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),  # includes {context}
        ("human", "{input}"),
    ]
)

question_answer_chain = create_stuff_documents_chain(chat_model, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# --- routes ---
@app.route("/")
def index():
    return render_template("chat.html")

@app.route("/get", methods=["POST"])
def chat():
    msg = (request.form.get("msg") or "").strip()
    if not msg:
        return "Please enter a question."
    resp = rag_chain.invoke({"input": msg})
    # Optional debug:
    # print("Docs used:", [d.metadata.get("source") for d in resp.get("context", [])])
    return str(resp.get("answer", "")).strip()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
