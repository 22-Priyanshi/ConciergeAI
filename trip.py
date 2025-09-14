#!/usr/bin/env python3
"""
travel_agent.py
A simple LangGraph-based travel planner agent using Gemini + LangChain + SerpAPI.
"""

import os
import sys
import json
import logging
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

# LangGraph
from langgraph.graph import StateGraph, END

# SerpAPI official client
from serpapi import GoogleSearch

# Load .env
load_dotenv()

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger(__name__)

# -------------------------
# SerpAPI helper
# -------------------------
def search_hotels_and_restaurants(destination: str, budget: str, api_key: str):
    """Query SerpAPI for hotels and restaurants in the destination."""
    hotels_params = {
        "engine": "google_hotels",
        "q": f"hotels in {destination} {budget} budget",
        "check_in_date": "2025-09-20",
        "check_out_date": "2025-09-25",
        "adults": "1",
        "currency": "USD",
        "api_key": api_key,
    }

    restaurants_params = {
        "engine": "google_maps",
        "q": f"best restaurants in {destination}",
        "type": "search",
        "api_key": api_key,
    }

    hotels = GoogleSearch(hotels_params).get_dict()
    restaurants = GoogleSearch(restaurants_params).get_dict()

    return {
        "hotels": hotels.get("properties", [])[:3],      # top 3 hotels
        "restaurants": restaurants.get("local_results", [])[:3],  # top 3 restaurants
    }


# -------------------------
# Build Chains
# -------------------------
def build_chains(llm):
    research_prompt = PromptTemplate(
        input_variables=["destination", "num_days", "activities"],
        template=(
            "You are a travel researcher. Write a summary for {destination} for a {num_days}-day trip. "
            "Include climate, safety tips, top attractions, and activities matching {activities}."
        ),
    )
    research_chain = research_prompt | llm

    hotels_prompt = PromptTemplate(
        input_variables=["destination", "budget", "serp_results"],
        template=(
            "You are a travel assistant. Based on the following SerpAPI results:\n"
            "{serp_results}\n\n"
            "Suggest the top 3 hotels and top 3 restaurants in {destination} for a {budget} budget. "
            "Output in JSON with keys 'hotels' and 'restaurants'."
        ),
    )
    hotels_chain = hotels_prompt | llm

    planner_prompt = PromptTemplate(
        input_variables=["destination", "num_days", "activities", "research_summary", "hotels_info"],
        template=(
            "Plan a {num_days}-day itinerary for {destination}. Traveler enjoys {activities}. "
            "Use research: {research_summary} and hotels info: {hotels_info}. "
            "Return JSON with itinerary (list of days)."
        ),
    )
    planner_chain = planner_prompt | llm

    return {"research": research_chain, "hotels": hotels_chain, "planner": planner_chain}


# -------------------------
# Build LangGraph Agent
# -------------------------
def build_agent(chains, serpapi_key: str):
    g = StateGraph(dict)   # state is just a dict

    @g.add_node
    def research_node(state):
        out = chains["research"].invoke({
            "destination": state["destination"],
            "num_days": state["num_days"],
            "activities": state["activities"],
        })
        state["research_summary"] = out.content if hasattr(out, "content") else str(out)
        return state

    @g.add_node
    def hotels_node(state):
        serp_results = search_hotels_and_restaurants(
            state["destination"], state["budget"], serpapi_key
        )
        out = chains["hotels"].invoke({
            "destination": state["destination"],
            "budget": state["budget"],
            "serp_results": json.dumps(serp_results),
        })
        state["hotels_info"] = out.content if hasattr(out, "content") else str(out)
        return state

    @g.add_node
    def planner_node(state):
        out = chains["planner"].invoke({
            "destination": state["destination"],
            "num_days": state["num_days"],
            "activities": state["activities"],
            "research_summary": state["research_summary"],
            "hotels_info": state["hotels_info"],
        })
        state["itinerary"] = out.content if hasattr(out, "content") else str(out)
        return state

    # ✅ Add entrypoint
    g.add_edge("__start__", "research_node")

    # Connect nodes
    g.add_edge("research_node", "hotels_node")
    g.add_edge("hotels_node", "planner_node")
    g.add_edge("planner_node", END)

    return g.compile()


# -------------------------
# Run Example
# -------------------------
if __name__ == "__main__":
    GOOGLE_KEY = os.environ.get("GOOGLE_API_KEY")
    SERPAPI_KEY = os.environ.get("SERPAPI_KEY")

    if not GOOGLE_KEY:
        print("Set GOOGLE_API_KEY in .env first.")
        sys.exit(1)
    if not SERPAPI_KEY:
        print("Set SERPAPI_KEY in .env first.")
        sys.exit(1)

    # Use Gemini (via LangChain wrapper)
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",   # or "gemini-1.5-pro"
        google_api_key=GOOGLE_KEY
    )

    chains = build_chains(llm=llm)
    agent = build_agent(chains, SERPAPI_KEY)

    state = {
        "destination": "Paris",
        "num_days": 5,
        "activities": "museum, food, walking tours",
        "budget": "mid-range",
    }

    result = agent.invoke(state)

    print("\n=== Travel Research ===\n", result.get("research_summary", ""))
    print("\n=== Hotels & Restaurants ===\n", result.get("hotels_info", ""))
    print("\n=== Itinerary ===\n", result.get("itinerary", ""))
