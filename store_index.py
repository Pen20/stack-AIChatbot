from dotenv import load_dotenv
import os
from pathlib import Path

from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore

from src.helper import (
    load_csv_file,
    filter_to_minimal_docs,
    text_split,
    download_hugging_face_embeddings,
)

load_dotenv()

# --- Config ---
CSV_PATH = Path("data/predicting_errors.csv")
INDEX_NAME = "errors-chatbot"
NAMESPACE = "csv"           # optional; helps organize data
DIMENSION = 384             # all-MiniLM-L6-v2

# Env vars
PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
if not PINECONE_API_KEY:
    raise RuntimeError("PINECONE_API_KEY not set in environment.")

# 1) Load CSV as Documents
# If you have a specific text column, pass it via text_column="your_column"
extracted_data = load_csv_file(CSV_PATH)  # or load_csv_file(CSV_PATH, text_column="text")
filter_data = filter_to_minimal_docs(extracted_data)
text_chunks = text_split(filter_data)

# 2) Embeddings
embeddings = download_hugging_face_embeddings()

# 3) Pinecone client
pc = Pinecone(api_key=PINECONE_API_KEY)

# 4) Ensure index exists
existing = [ix.name for ix in pc.list_indexes()]
if INDEX_NAME not in existing:
    pc.create_index(
        name=INDEX_NAME,
        dimension=DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

# 5) Upsert documents
docsearch = PineconeVectorStore.from_documents(
    documents=text_chunks,
    embedding=embeddings,
    index_name=INDEX_NAME,
    namespace=NAMESPACE,
)

print(f"Upserted {len(text_chunks)} chunks into index '{INDEX_NAME}' (namespace='{NAMESPACE}').")
