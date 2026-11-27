# import chromadb
# from sentence_transformers import SentenceTransformer

# model = SentenceTransformer("all-MiniLM-L6-v2")
# client = chromadb.PersistentClient(path="chroma_db")
# collection = client.get_collection("my_docs")


# def retrieve(question, k=3):
#     """Find the k chunks most similar to the question."""
#     q_embedding = model.encode([question]).tolist()
#     results = collection.query(query_embeddings=q_embedding, n_results=k)
#     return results


# if __name__ == "__main__":
#     while True:
#         question = input("\nAsk a question (or type exit): ")
#         if question.lower() == "exit":
#             break

#         results = retrieve(question)
#         for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
#             print("\n--- From:", meta["source"], "| page", meta["page"], "---")
#             print(doc[:400])


import os
import chromadb
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()
llm = Groq(api_key=os.getenv("GROQ_API_KEY"))
LLM_MODEL = "openai/gpt-oss-120b"

embedder = SentenceTransformer("all-MiniLM-L6-v2")
db = chromadb.PersistentClient(path="chroma_db")
collection = db.get_collection("my_docs")


def retrieve(question, k=3):
    q_embedding = embedder.encode([question]).tolist()
    return collection.query(query_embeddings=q_embedding, n_results=k)


def answer(question):
    results = retrieve(question)
    chunks = results["documents"][0]
    metas = results["metadatas"][0]

    context = "\n\n".join(chunks)
    prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I couldn't find that in the documents."

Context:
{context}

Question: {question}"""

    response = llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    text = response.choices[0].message.content
    sources = sorted({f"{m['source']} (page {m['page']})" for m in metas})
    return text, sources


if __name__ == "__main__":
    while True:
        question = input("\nAsk a question (or type exit): ")
        if question.lower() == "exit":
            break
        text, sources = answer(question)
        print("\nAnswer:", text)
        print("Sources:", ", ".join(sources))