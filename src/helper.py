from pathlib import Path
from typing import List, Optional, Union

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import CSVLoader
from langchain_community.embeddings import HuggingFaceEmbeddings


# Load a single CSV file as Documents
def load_csv_file(
    csv_path: Union[str, Path],
    text_column: Optional[str] = None,   # e.g., "text", "body", "question"
    encoding: str = "utf-8",
) -> List[Document]:
    """
    Converts each CSV row into a LangChain Document.
    If `text_column` is provided, the column is used as page_content.
    Otherwise, the whole row is stringified.
    """
    loader_kwargs = {"encoding": encoding}
    if text_column:
        loader_kwargs["source_column"] = text_column

    loader = CSVLoader(file_path=str(csv_path), **loader_kwargs)
    return loader.load()


def filter_to_minimal_docs(docs: List[Document]) -> List[Document]:
    """
    Keep only page_content and 'source' in metadata.
    """
    minimal_docs: List[Document] = []
    for doc in docs:
        src = doc.metadata.get("source")
        minimal_docs.append(
            Document(
                page_content=doc.page_content,
                metadata={"source": src},
            )
        )
    return minimal_docs


def text_split(
    extracted_data: List[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 20,
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(extracted_data)


def download_hugging_face_embeddings():
    """
    384-dim embeddings; ensure Pinecone index dimension=384.
    """
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
