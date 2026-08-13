# MCE HR AI Agent 🤖🎓

An intelligent, document-aware Human Resources Assistant developed for **Malnad College of Engineering (MCE), Hassan** by the **Department of Artificial Intelligence & Machine Learning (AIML)**. 

This agent streamlines HR processes, answers faculty and staff policy inquiries, and automates administrative calculations using Retrieval-Augmented Generation (RAG) and specialized tool execution powered by LangChain and Cohere.

---

## 🌟 Key Features

- 📑 **MCE HR Policy RAG System**: Automatically ingests and indexes official MCE HR manuals, service rules, leave guidelines, and ICT policies from PDFs and text documents using FAISS vector storage.
- 🧮 **HR Arithmetic & Allowance Tool**: Performs quick administrative calculations including leave balance deductions, tenure calculations, and salary allowance adjustments.
- 🌐 **External Norms & Institutional Search**: Integrates DuckDuckGo web search to retrieve current regulatory guidelines from VTU, AICTE, and the Government of Karnataka when needed.
- ⚡ **Cohere AI Engine**: Powered by Cohere's latest command models for high-speed, reliable, and context-aware natural language reasoning.

---

## 🏗️ System Architecture

```
+-----------------------------------------------------------------------+
|                             User Query                                |
+-----------------------------------------------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|                 MCE AIML HR AI Agent (LangChain)                     |
+-----------------------------------------------------------------------+
      |                           |                          |
      v                           v                          v
+-------------------+   +-------------------+   +--------------------------+
|  mce_hr_policy_   |   |   hr_calculator   |   |   search_tool            |
|  lookup (RAG)     |   |   (Arithmetic)    |   |   (DuckDuckGo / Wikipedia)   |
+-------------------+   +-------------------+   +--------------------------+
      |                                                      |
      v                                                      v
[ FAISS Vector DB ]                                   [ External Web / VTU ]
  (hr_docs/*.pdf)
```

---

## 📂 Repository Structure

```text
├── hr_docs/                # Directory containing MCE HR manuals (PDFs, TXT)
├── .env.example            # Environment variable template
├── agent_demo.py           # Main agent pipeline and implementation script
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or higher
- A Cohere API key (obtainable from [Cohere Dashboard](https://dashboard.cohere.com/))

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/mce-hr-ai-agent.git
   cd mce-hr-ai-agent
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # On Windows (PowerShell/CMD):
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up Environment Variables:**
   Create a `.env` file in the root directory:
   ```env
   CO_API_KEY=your_cohere_api_key_here
   ```

---

## 📄 Adding HR Documents

Place all relevant MCE HR manuals, service booklets, leave policy PDFs, or text documents into the `./hr_docs` directory:

```bash
mkdir -p hr_docs
# Copy your MCE HR PDF files into ./hr_docs/
```

When launched, the agent automatically ingests, chunks, and indexes all documents into a FAISS vector database.

---

## 💡 Usage

Run the agent script in your terminal:

```bash
python agent_demo.py
```

### Example Interaction

```text
==================================================
  MCE Hassan - AIML Dept HR AI Agent Initialized   
==================================================

Ask the MCE HR AI Agent a question: How many casual leaves are permanent faculty entitled to per year at MCE?

--- HR Agent Response ---

According to the MCE HR Policy guidelines (Section 4: Leave Regulations), permanent faculty members are eligible for 15 days of Casual Leave (CL) per calendar year...
```

---

## 🛠️ Tech Stack

- **Framework**: [LangChain](https://www.langchain.com/)
- **LLM Engine**: [Cohere Chat API](https://cohere.com/)
- **Vector Indexing**: [FAISS (Facebook AI Similarity Search)](https://github.com/facebookresearch/faiss)
- **Document Loaders**: PyPDF, TextLoader
- **Web Tools**: DuckDuckGo Search, Wikipedia API

---

## 🤝 Contributing

Contributions are welcome from MCE students, faculty, and developers! Feel free to submit a Pull Request or open an Issue for bug reports or feature requests.

---

## 📜 License

Distributed under the MIT License. Developed for educational and institutional demonstration purposes at **Malnad College of Engineering, Hassan**.
