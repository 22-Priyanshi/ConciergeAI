# PDF Loader
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter

# Gemini Embeddings + LLM
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

# Vector Store
from langchain_community.vectorstores import FAISS

# RAG Chain
from langchain.chains import RetrievalQA
from dotenv import load_dotenv

# ✅ Load environment variables (make sure your .env contains GOOGLE_API_KEY)
load_dotenv()


# === Step 1: Load multiple PDFs ===
def extract_pdf_docs(pdf_paths):
    all_docs = []
    for path in pdf_paths:
        loader = PyPDFLoader(path)
        docs = loader.load()   # each page becomes a Document
        all_docs.extend(docs)  # merge all documents
    return all_docs


# === Step 2: Create Vector DB ===
def create_vector_db(docs):
    # Split into chunks
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(docs)

    # Convert chunks into embeddings (Gemini)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

    # Store in FAISS
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore


# === Step 3: Create RAG Agent ===
def create_rag_agent(vectorstore):
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash")  # or gemini-1.5-pro
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        chain_type="stuff"
    )
    return qa_chain


# === Example Usage ===
if __name__ == "__main__":
    # Add multiple books here
    pdf_paths = ["essay.pdf", "Reformers.pdf", "Sir Syed Ahmed Khan.pdf"]

    # Load PDFs
    docs = extract_pdf_docs(pdf_paths)

    # Create Vector DB
    vectorstore = create_vector_db(docs)

    # Build Agent
    qa_agent = create_rag_agent(vectorstore)

    print("\n✅ PDF Knowledge Base Ready! Ask your questions (type 'quit' or 'exit' to stop)\n")

    while True:
        query = input("❓ Your Question: ")
        if query.lower() in ["quit", "exit", "qui"]:
            print("👋 Exiting... Goodbye!")
            break
        answer = qa_agent.invoke(query)
        print("💡 Answer:", answer["result"], "\n")
