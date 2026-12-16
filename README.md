# Local PDF Study Assistant

A Python-based local PDF study assistant that allows users to ask questions about their study materials and receive answers based on the content of uploaded PDF documents.

## Features

- Extract text from multiple PDF files.
- Split extracted text into smaller chunks.
- Generate text embeddings using Sentence Transformers.
- Store and search embeddings using FAISS.
- Generate answers using a locally running Ollama language model.
- Display source PDF filenames and page numbers.
- Respond with "Not found in the notes" when relevant information cannot be retrieved.

## Technologies Used

- Python
- PyMuPDF
- Sentence Transformers
- FAISS
- NumPy
- Ollama
- Qwen 2.5

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/local-pdf-study-assistant.git
cd local-pdf-study-assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and start Ollama

Download Ollama from https://ollama.com/

Pull the required model:

```bash
ollama pull qwen2.5:3b
```

### 5. Run the application

```bash
python main.py
```

Ask questions about your PDF documents in the terminal.

Type `exit` to close the application.

## How It Works

1. Extracts text and page information from PDF documents.
2. Splits extracted text into smaller chunks.
3. Converts chunks into numerical embeddings.
4. Stores embeddings in a FAISS vector index.
5. Retrieves relevant chunks based on the user's question.
6. Sends retrieved content to Ollama for answer generation.
7. Displays the generated answer and its source pages.

