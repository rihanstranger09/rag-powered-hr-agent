# College HR AI Agent

A Streamlit-based **HR AI Assistant** developed for college employees to answer questions related to HR policies, leave rules, employee benefits, service rules, pay structure, code of conduct, and administrative procedures.

The system allows users to upload HR policy documents, indexes them locally, and then answers employee queries using a **Retrieval-Augmented Generation (RAG)** pipeline powered by **Cohere**, **LangChain**, and **Chroma**.

This project is developed as an internal AI assistant for the **Department of Artificial Intelligence & Machine Learning**.

---

## Overview

The College HR AI Agent helps faculty, staff, and administrative employees quickly find information from official HR policy documents.

Instead of manually searching through long policy manuals, employees can ask questions in natural language and receive concise, policy-based answers with source references.

Example questions:

- How many casual leave days are available per year?
- What is the procedure for applying for medical leave?
- What documents are required for on-duty leave approval?
- How is HRA calculated?
- What are the employee code of conduct guidelines?
- What benefits are available for permanent staff?

---

## Features

- Upload HR policy documents through the Streamlit interface
- Supports:
  - PDF files
  - TXT files
- Automatically extracts text from uploaded documents
- Splits documents into smaller chunks for better retrieval
- Stores document embeddings locally using Chroma
- Answers questions using Cohere large language models
- Uses only uploaded HR policy documents as the knowledge base
- Shows retrieved source files, page numbers, and chunk details
- Maintains chat history during the session
- Allows clearing indexed documents and restarting the knowledge base
- Professional HR-focused system prompt
- Local document storage for privacy

---

## Technology Stack

| Component | Technology |
|---|---|
| User Interface | Streamlit |
| LLM Provider | Cohere |
| Language Model | `command-a-plus-05-2026` |
| Embedding Model | `embed-english-v3.0` |
| RAG Framework | LangChain |
| Vector Database | Chroma |
| Document Parsing | pypdf |
| Environment Variables | python-dotenv |
| Language | Python |

---

## Project Structure

After setting up the project, the folder structure should look like this:

```text
hr-agent/
│
├── hr_agent_app.py
├── requirements.txt
├── .env
└── README.md