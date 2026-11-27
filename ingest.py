import os
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

DATA_DIR = "data"
DB_DIR = "chroma_db"
COLLECTION_NAME = "my_docs"
EMBED_MODEL = "all-MiniLM-L6-v2"


def load_documents():
    """Read every PDF and TXT file in the data folder."""
    docs = []
    for filename in os.listdir(DATA_DIR):
        path = os.path.join(DATA_DIR, filename)
        if filename.lower().endswith(".pdf"):
            reader = PdfReader(path)
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append({"text": text, "source": filename, "page": page_num})
        elif filename.lower().endswith(".txt"):
            with open(path, encoding="utf-8") as f:
                text = f.read()
            if text.strip():
                docs.append({"text": text, "source": filename, "page": 1})
    return docs


def chunk_documents(docs):
    """Split each document into small overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = []
    for doc in docs:
        for piece in splitter.split_text(doc["text"]):
            chunks.append(
                {"text": piece, "source": doc["source"], "page": doc["page"]}
            )
    return chunks


def main():
    print("Loading documents...")
    docs = load_documents()
    if not docs:
        print("No documents found in the data/ folder.")
        return
    print(f"Loaded {len(docs)} pages/files")

    print("Splitting into chunks...")
    chunks = chunk_documents(docs)
    print(f"Created {len(chunks)} chunks")

    print("Loading embedding model (first run downloads ~90MB)...")
    model = SentenceTransformer(EMBED_MODEL)

    print("Creating embeddings...")
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True).tolist()

    print("Saving to vector database...")
    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)  # start fresh each run
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    collection.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=texts,
        embeddings=embeddings,
        metadatas=[{"source": c["source"], "page": c["page"]} for c in chunks],
    )
    print(f"Done! Stored {len(chunks)} chunks in '{DB_DIR}'")


if __name__ == "__main__":
    main()