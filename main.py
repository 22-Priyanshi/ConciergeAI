from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.utilities import GoogleSerperAPIWrapper
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize LLM & Search Tool
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
search_tool = GoogleSerperAPIWrapper()

# Define Agent State
class AgentState(TypedDict):
    query: str                         
    search_results: str
    final_answer: str

# Step 1: Search Google
def search_node(state: AgentState) -> AgentState:
    query = state["query"]
    results = search_tool.run(query)
    state["search_results"] = results
    return state

# Step 2: Extract Answer with LLM
def answer_node(state: AgentState) -> AgentState:
    query = state["query"]
    search_results = state["search_results"]

    # Ask LLM to extract useful info from search results
    prompt = f"""
    You are a helpful assistant. 
    The user asked: "{query}"
    I searched the web and got these results:

    {search_results}

    Please provide a clear and concise final answer to the user based only on the search results.
    """

    response = llm.invoke(prompt)
    state["final_answer"] = response.content
    return state

# Build Workflow
workflow = StateGraph(AgentState)

workflow.add_node("search", search_node)
workflow.add_node("answer", answer_node)

workflow.add_edge(START, "search")
workflow.add_edge("search", "answer")
workflow.add_edge("answer", END)

graph = workflow.compile()

# --- Chatbot Style Interaction ---
print("👋 Hello! I am your AI assistant. How can I help you today?")
user_query = input("📝 Your query: ")

query_input = {"query": user_query}
result = graph.invoke(query_input)

print("\n🔍 Search Results:\n", result["search_results"])
print("\n💡 Final Answer:\n", result["final_answer"])
