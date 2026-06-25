# Regulations RAG Assistant

A citation-backed Retrieval-Augmented Generation assistant for querying university admission and examination regulations.

This project helps students ask natural-language questions about official university documents such as admission regulations, examination rules, program-specific requirements, and academic procedures. The assistant retrieves relevant sections from uploaded PDF or TXT documents, generates a grounded answer, and shows citations with the source document and page number.

## Problem

University regulations are often long, formal, and difficult to navigate. Students may need to answer practical questions such as:

* What are the admission requirements for the Data Science master program?
* How many times can an exam be repeated?
* What are the rules for the master thesis?
* What happens if an exam is failed?
* Which document contains a specific rule?

Manually searching multiple PDFs is slow and error-prone. A normal chatbot may also hallucinate rules if it is not grounded in the official documents.

## Solution

This project builds a local RAG pipeline that answers questions using only uploaded university regulation documents.

The system:

1. Loads PDF and TXT files from Azure Blob Storage.
2. Extracts text from PDFs page by page.
3. Splits documents into searchable chunks.
4. Creates embeddings using GitHub Models.
5. Stores the vectors locally in ChromaDB.
6. Retrieves relevant chunks for each question.
7. Generates a citation-backed answer using a GitHub-hosted LLM.
8. Displays the source document, page number, chunk ID, and retrieved evidence.

## How It Helps

The assistant helps students by:

* reducing time spent searching long regulation PDFs;
* answering questions in plain language;
* showing the exact document and page used for each answer;
* reducing hallucination by grounding answers in retrieved evidence;
* supporting both official PDFs and personal TXT notes;
* keeping sensitive documents out of the public GitHub repository.

This project is designed as an educational AI engineering project, not as an official university advice system.

## Example Questions

```text
What are the admission requirements for the Data Science master program?

How many times can I repeat a failed exam?

What are the thesis requirements?

What documents are used to answer this question?

Does the answer come from admission regulations or examination regulations?
```

## Example Output

```text
Answer:
According to the Data Science admission regulations, applicants must meet the stated academic and program-specific requirements [S1].

Sources:
[S1] admission_regulations_master_data_science.pdf | page 3 | chunk 1 | distance 0.3241

Retrieved Evidence:
[S1] admission_regulations_master_data_science.pdf | Type: pdf | Page: 3 | Chunk: 1
...
```

## Architecture

```text
Azure Blob Storage
        |
        v
PDF/TXT Loader
        |
        v
Text Extraction
        |
        v
Chunking
        |
        v
GitHub Models Embeddings
        |
        v
ChromaDB Local Vector Store
        |
        v
Retriever
        |
        v
GitHub Models LLM
        |
        v
Citation-Backed Answer
```

## Tech Stack

* Python
* Azure Blob Storage
* ChromaDB
* GitHub Models API
* OpenAI-compatible Python client
* pypdf
* python-dotenv

## Project Structure

```text
regulations-rag-assistant/
├── azure_loader.py
├── github_embeddings.py
├── index_documents.py
├── rag_query.py
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Important Security Notes

This repository should not contain:

```text
.env
chroma_db/
*.pdf
Azure connection strings
GitHub tokens
extracted document text
private student data
```

Only the source code should be committed.

Documents should remain in private Azure Blob Storage or another secure storage location.

## Environment Variables

Create a `.env` file locally:

```env
GITHUB_TOKEN=your_github_token_here
GITHUB_MODEL=openai/gpt-4o-mini
GITHUB_EMBEDDING_MODEL=openai/text-embedding-3-small
GITHUB_MODELS_BASE_URL=https://models.github.ai/inference

AZURE_STORAGE_CONNECTION_STRING=your_azure_storage_connection_string_here
AZURE_BLOB_CONTAINER=rag-documents

CHROMA_DB_PATH=./chroma_db
CHROMA_COLLECTION=azure_rag_docs
```

Do not commit `.env`.

## Setup

Create and activate a Python virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

If `requirements.txt` has not been generated yet:

```bash
pip install python-dotenv openai chromadb azure-storage-blob pypdf
pip freeze > requirements.txt
```

## Upload Documents

Upload your documents to the Azure Blob Storage container.

Recommended file names:

```text
admission_regulations_master_data_science.pdf
admission_regulations_tu.pdf
examination_regulations_data_science.pdf
project_notes.txt
faq.txt
```

PDF and TXT files are both supported.

## Build the Index

Run:

```bash
python azure_loader.py
```

This checks whether documents can be loaded from Azure.

Then run:

```bash
python index_documents.py
```

This extracts, chunks, embeds, and stores the documents in ChromaDB.

## Ask Questions

Run:

```bash
python rag_query.py
```

Then ask a question about the uploaded regulations.

Example:

```text
What are the admission requirements for the Data Science master program?
```

## Current Features

* Loads documents from Azure Blob Storage
* Supports PDF and TXT files
* Extracts PDF text page by page
* Stores page numbers as metadata
* Uses GitHub Models for embeddings
* Uses ChromaDB as a local vector database
* Retrieves relevant document chunks
* Generates grounded answers
* Shows source citations
* Prints retrieved evidence for inspection

## Limitations

* The assistant is not an official university advisor.
* Answers depend on the quality and completeness of the uploaded documents.
* Scanned PDFs may not work unless OCR is added.
* Page extraction may vary depending on PDF formatting.
* The current version runs locally.
* The current version uses simple retrieval and does not yet include agentic routing.

## Roadmap

### Phase 1: Local RAG

* Load documents from Azure Blob Storage
* Extract PDF and TXT content
* Chunk and embed documents
* Store vectors in ChromaDB
* Query documents with citations

### Phase 2: Agentic Tooling

* Convert the RAG query function into a tool
* Add LangGraph
* Let the agent choose between document search, web search, or direct response

### Phase 3: Self-Correction

* Add answer evaluation
* Add query rewriting
* Add retrieval retry logic
* Add a strict maximum iteration limit

### Phase 4: Azure Deployment

* Wrap the agent in an Azure Function
* Expose the system as an HTTP API
* Configure secrets through Azure application settings
* Deploy serverlessly

## Disclaimer

This project is for educational and personal use. It does not provide official academic, legal, or administrative advice. Students should always verify important decisions with the official university documents or the responsible university office.
