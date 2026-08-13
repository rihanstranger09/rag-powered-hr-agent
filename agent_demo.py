import os
import glob
from dotenv import load_dotenv

# LangChain components
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_cohere import ChatCohere, CohereEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.agents import create_agent
from langchain.tools import tool

# Basic tools
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

load_dotenv()

cohere_api_key = os.getenv("CO_API_KEY") or os.getenv("COHERE_API_KEY")
if not cohere_api_key:
    raise RuntimeError("Set CO_API_KEY or COHERE_API_KEY in your .env file.")

# Initialize LLM & Embeddings
embeddings = CohereEmbeddings(cohere_api_key=cohere_api_key, model="embed-english-v3.0")
model = ChatCohere(
    model="command-a-03-2025",
    temperature=0,
    cohere_api_key=cohere_api_key
)

# ==========================================
# TOOL 1: MCE HR Policy Document Knowledge Base (RAG)
# ==========================================

def build_or_load_vectorstore(docs_folder="./hr_docs"):
    """
    Loads MCE HR Policy PDFs/Texts from a folder, embeds them,
    and returns a retriever for HR policy lookup.
    """
    documents = []
    if os.path.exists(docs_folder):
        for filepath in glob.glob(f"{docs_folder}/*.*"):
            if filepath.endswith(".pdf"):
                loader = PyPDFLoader(filepath)
                documents.extend(loader.load())
            elif filepath.endswith(".txt"):
                loader = TextLoader(filepath)
                documents.extend(loader.load())

    if not documents:
        # Placeholder vectorstore if no files uploaded yet
        return None

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    splits = text_splitter.split_documents(documents)
    vectorstore = FAISS.from_documents(splits, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 3})

# Initialize local HR Retriever
hr_retriever = build_or_load_vectorstore()

@tool
def mce_hr_policy_lookup(query: str) -> str:
    """
    Search and retrieve official Malnad College of Engineering (MCE) HR Manual policy guidelines, 
    leave regulations, employee benefits, code of conduct, and administrative rules.
    """
    if hr_retriever is None:
        return (
            "No HR documents have been indexed yet in local storage. "
            "Please fall back to general institutional web search."
        )
    docs = hr_retriever.invoke(query)
    return "\n\n".join([doc.page_content for doc in docs])

# ==========================================
# TOOL 2: HR Salary & Leave Allowance Calculator
# ==========================================

@tool
def hr_calculator(
    val1: float,
    val2: float,
    operation: str
) -> str:
    """
    Perform HR-related arithmetic calculations like leave balance deductions, 
    gratuity formulas, DA/HRA additions, or salary calculations.
    
    Operations: add, subtract, multiply, divide
    """
    if operation == "add":
        return str(val1 + val2)
    elif operation == "subtract":
        return str(val1 - val2)
    elif operation == "multiply":
        return str(val1 * val2)
    elif operation == "divide":
        if val2 == 0:
            return "Error: Division by zero."
        return str(val1 / val2)
    return "Unknown operation."

# ==========================================
# TOOL 3 & 4: General Information Tools
# ==========================================

search_tool = DuckDuckGoSearchRun()

wikipedia_api = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=1500)
wikipedia_tool = WikipediaQueryRun(api_wrapper=wikipedia_api)

# ==========================================
# Tool Collection & Agent Setup
# ==========================================

tools = [
    mce_hr_policy_lookup,
    hr_calculator,
    search_tool,
    wikipedia_tool
]

system_instruction = """
You are the official HR AI Assistant for Malnad College of Engineering (MCE), Hassan, developed by the Department of Artificial Intelligence & Machine Learning (AIML).

Your core task is to assist faculty, staff, and administration with queries regarding MCE HR policies, service rules, leave quotas, pay scales, ICT guidelines, and institutional procedures.

Guidelines:
1. Always prioritize `mce_hr_policy_lookup` to consult official internal MCE policy documents.
2. Use `hr_calculator` for computing leave balances, tenure, prorated salaries, or allowance calculations.
3. Fall back to `DuckDuckGoSearchRun` for current external administrative norms (AICTE, VTU, Government of Karnataka rules) or additional institutional references.
4. Maintain a clear, professional, empathetic, and scannable response format tailored for college faculty and employees.
"""

agent = create_agent(
    model=model,
    tools=tools,
    system_prompt=system_instruction
)

# ==========================================
# Execution Loop
# ==========================================

if __name__ == "__main__":
    print("==================================================")
    print("  MCE Hassan - AIML Dept HR AI Agent Initialized   ")
    print("==================================================")
    
    question = input("\nAsk the MCE HR AI Agent a question: ")

    response = agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": question
            }
        ]
    })

    print("\n--- HR Agent Response ---\n")
    print(response["messages"][-1].content)
