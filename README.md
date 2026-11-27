# 💬 RAG Chatbot: Chat with Your Documents

A Retrieval-Augmented Generation (RAG) chatbot that answers questions from your PDFs and shows the source page for each answer. If the answer isn't in the documents, it says so instead of guessing.

![Chatbot screenshot](screenshot.png)

## Features
- Answers questions using only your own documents
- Shows source file and page numbers
- Says "I couldn't find that in the documents" for out-of-scope questions
- Simple chat interface in the browser

## Tools Used
| Tool | Purpose |
|---|---|
| Python | Main programming language |
| pypdf | Reads text from PDF files |
| LangChain Text Splitters | Splits documents into overlapping chunks |
| Sentence Transformers (all-MiniLM-L6-v2) | Creates embeddings from text |
| ChromaDB | Stores embeddings and finds similar chunks |
| Groq API | LLM that writes the answers |
| Streamlit | Chat user interface |
| python-dotenv | Loads the API key from a `.env` file |

## How It Works
1. `ingest.py` loads the PDFs and splits them into chunks
2. Each chunk is converted into an embedding and saved in ChromaDB
3. When you ask a question, it is embedded and the 3 most similar chunks are retrieved
4. The chunks are sent to the LLM as context, with an instruction to answer only from them
5. The answer is shown with its source pages

## Setup

**1. Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/rag-chatbot.git
cd rag-chatbot
```

**2. Create and activate a virtual environment**
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

**3. Install the libraries**
```bash
pip install -r requirements.txt
```

**4. Add your Groq API key**

Create a free key at [console.groq.com](https://console.groq.com), then create a file named `.env` containing:
```
GROQ_API_KEY=your_key_here
```

**5. Add your documents**

Create a folder named `data` and put your PDF or TXT files inside it.

**6. Build the database**
```bash
python ingest.py
```

**7. Run the app**
```bash
streamlit run app.py
```

## Project Structure
```
├── app.py             # Streamlit chat interface
├── chat.py            # Retrieval + LLM answering
├── ingest.py          # Loads, chunks, embeds, and stores documents
├── requirements.txt   # Python dependencies
└── data/              # Your documents (not included)
```

## Future Improvements
- Upload PDFs directly in the app
- Chat memory for follow-up questions
- Show the source text next to each answer

## Author
[Your name], [LinkedIn profile link]
