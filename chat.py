import os
import json
import streamlit as st
from datetime import datetime, date
from serpapi import GoogleSearch
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Any

# 🔑 API KEYS
SERPAPI_KEY = os.getenv("SERPAPI_KEY", "your-serpapi-key")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "your-google-api-key")

# 🌍 IATA → City Mapping (same as before)
IATA_TO_CITY = {
    "BOM": "Mumbai", "DEL": "Delhi", "DXB": "Dubai", "JFK": "New York",
    "LHR": "London", "SIN": "Singapore", "SYD": "Sydney"
    # Add more if needed
}

# ================= #
# Helper Functions
# ================= #
def format_datetime(iso_string):
    try:
        dt = datetime.strptime(iso_string, "%Y-%m-%d %H:%M")
        return dt.strftime("%I:%M %p")
    except:
        return "N/A"

def fetch_flights(source, destination, departure_date, return_date, budget):
    cabin_map = {"Economy": "economy", "Standard": "business", "Luxury": "first"}
    cabin = cabin_map.get(budget, "economy")

    params = {
        "engine": "google_flights",
        "departure_id": source,
        "arrival_id": destination,
        "outbound_date": str(departure_date),
        "return_date": str(return_date),
        "currency": "INR",
        "hl": "en",
        "cabin": cabin,
        "api_key": SERPAPI_KEY
    }
    search = GoogleSearch(params)
    results = search.get_dict()
    return results.get("best_flights", [])

def extract_cheapest_flights(flights):
    results = []
    for f in flights:
        airline = "Unknown"
        departure_time = "N/A"
        arrival_time = "N/A"

        if "flights" in f and len(f["flights"]) > 0:
            airlines = [leg.get("airline", "Unknown") for leg in f["flights"]]
            airline = ", ".join(airlines)

            dep_time = f["flights"][0].get("departure_airport", {}).get("time", "N/A")
            arr_time = f["flights"][-1].get("arrival_airport", {}).get("time", "N/A")

            departure_time = format_datetime(dep_time)
            arrival_time = format_datetime(arr_time)

        results.append({
            "airline": airline,
            "price": f.get("price", "N/A"),
            "departure_time": departure_time,
            "arrival_time": arrival_time
        })

    return sorted(results, key=lambda x: x.get("price", float("inf")))[:3]

def extract_top_hotels(hotels):
    results = []
    for h in hotels:
        price = None
        if "rate_per_night" in h:
            price = h["rate_per_night"].get("lowest")
        elif "rates" in h and len(h["rates"]) > 0:
            price = h["rates"][0].get("price")

        results.append({
            "name": h.get("name", "Unknown"),
            "price": price,
            "rating": h.get("overall_rating", "N/A"),
            "address": h.get("address", "N/A")
        })

    return sorted(results, key=lambda x: x.get("price", float("inf")))[:3]

def safe_content(result):
    return result.content if isinstance(result.content, str) else str(result)

# ================= #
# LangGraph State
# ================= #
class TravelState(TypedDict, total=False):
    source: str
    destination: str
    departure_date: str
    return_date: str
    num_days: int
    travel_theme: str
    activity_preferences: str
    budget: str
    hotel_rating: str
    flights: List[Any]
    research: str
    hotels: List[Any]
    itinerary: str

# ================= #
# LangGraph Nodes (same as before)
# ================= #
def flight_node(state: TravelState):
    flights = fetch_flights(
        state["source"],
        state["destination"],
        state["departure_date"],
        state["return_date"],
        state["budget"]
    )
    state["flights"] = extract_cheapest_flights(flights)
    return state

def research_node(state: TravelState):
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash-exp", google_api_key=GOOGLE_API_KEY)
    prompt = f"""
    Research the best attractions and activities in {state['destination']} for a {state['num_days']}-day {state['travel_theme']} trip.
    The traveler enjoys: {state['activity_preferences']}.
    Budget: {state['budget']}, Hotel Rating: {state['hotel_rating']}.
    """
    result = llm.invoke(prompt)
    state["research"] = safe_content(result)
    return state

def hotel_node(state: TravelState):
    destination_city = IATA_TO_CITY.get(state["destination"], state["destination"])
    params = {
        "engine": "google_hotels",
        "q": f"hotels in {destination_city}",
        "check_in_date": state["departure_date"],
        "check_out_date": state["return_date"],
        "currency": "INR",
        "api_key": SERPAPI_KEY
    }
    search = GoogleSearch(params)
    results = search.get_dict()
    hotels = results.get("properties", [])
    state["hotels"] = extract_top_hotels(hotels)
    return state

def planner_node(state: TravelState):
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash-exp", google_api_key=GOOGLE_API_KEY)
    prompt = f"""
    Create a {state['num_days']}-day itinerary for a {state['travel_theme']} trip to {state['destination']}.
    Preferences: {state['activity_preferences']}.
    Budget: {state['budget']}, Hotel Rating: {state['hotel_rating']}.
    Research: {state['research']}
    Flights: {json.dumps(state['flights'])}
    Hotels: {json.dumps(state['hotels'])}
    """
    result = llm.invoke(prompt)
    state["itinerary"] = safe_content(result)
    return state

# Workflow
workflow = StateGraph(TravelState)
workflow.add_node("flights", flight_node)
workflow.add_node("research", research_node)
workflow.add_node("hotels", hotel_node)
workflow.add_node("planner", planner_node)
workflow.set_entry_point("flights")
workflow.add_edge("flights", "research")
workflow.add_edge("research", "hotels")
workflow.add_edge("hotels", "planner")
workflow.add_edge("planner", END)
app = workflow.compile()

# ================= #
# Conversational Chatbot UI
# ================= #
st.set_page_config(page_title="🧳 AI Travel Chatbot", layout="centered")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "travel_data" not in st.session_state:
    st.session_state.travel_data = TravelState()
if "step" not in st.session_state:
    st.session_state.step = 0

questions = [
    "👋 Hi! Where are you departing from? (IATA Code, e.g., BOM)",
    "Great! What is your destination? (IATA Code, e.g., DEL)",
    "When is your departure date? (YYYY-MM-DD)",
    "When is your return date? (YYYY-MM-DD)",
    "How many days will your trip be?",
    "What type of trip is this? (Adventure Trip / Relaxing Vacation / Cultural Tour)",
    "What activities do you enjoy? (e.g., hiking, food, museums)",
    "What’s your budget? (Economy / Standard / Luxury)",
    "What hotel rating do you prefer? (3⭐ / 4⭐ / 5⭐)"
]

# Show chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

from datetime import datetime

# Input from user
if prompt := st.chat_input("Type your answer..."):
    step = st.session_state.step
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Save answers into travel_data
    if step == 0:
        st.session_state.travel_data["source"] = prompt.upper()
    elif step == 1:
        st.session_state.travel_data["destination"] = prompt.upper()
    elif step == 2:
    # ✅ Parse departure date safely
        try:
            st.session_state.travel_data["departure_date"] = datetime.strptime(prompt, "%Y-%m-%d").date()
        except ValueError:
            st.session_state.travel_data["departure_date"] = prompt

    elif step == 3:
        # ✅ Parse return date safely
        try:
            st.session_state.travel_data["return_date"] = datetime.strptime(prompt, "%Y-%m-%d").date()
        except ValueError:
            st.session_state.travel_data["return_date"] = prompt

        # ✅ Auto-calculate num_days if both dates are valid
        dep = st.session_state.travel_data.get("departure_date")
        ret = st.session_state.travel_data.get("return_date")
        if isinstance(dep, date) and isinstance(ret, date):
            st.session_state.travel_data["num_days"] = (ret - dep).days
        else:
            st.session_state.travel_data["num_days"] = None

    elif step == 4:
        # ✅ Only ask for num_days if not auto-calculated
        if st.session_state.travel_data.get("num_days") is None:
            try:
                st.session_state.travel_data["num_days"] = int(prompt)
            except ValueError:
                st.session_state.travel_data["num_days"] = None

    elif step == 5:
        st.session_state.travel_data["travel_theme"] = prompt
    elif step == 6:
        st.session_state.travel_data["activity_preferences"] = prompt
    elif step == 7:
        st.session_state.travel_data["budget"] = prompt
    elif step == 8:
        st.session_state.travel_data["hotel_rating"] = prompt

        # ✅ All data collected, run planner
        with st.chat_message("assistant"):
            st.markdown("Perfect! 🚀 Generating your travel plan...")

        final_state = app.invoke(st.session_state.travel_data)

        # Show results
        with st.chat_message("assistant"):
            st.subheader("✈️ Flights")
            if final_state["flights"]:
                for f in final_state["flights"]:
                    st.markdown(
                        f"**{f['airline']}** | 💰 {f['price']} "
                        f"| ⏰ {f['departure_time']} → {f['arrival_time']}"
                    )

            st.subheader("🏨 Hotels")
            if final_state["hotels"]:
                for h in final_state["hotels"]:
                    st.markdown(
                        f"🏨 {h['name']} | 💰 ₹{h['price']} "
                        f"| ⭐ {h['rating']} | 📍 {h['address']}"
                    )

            st.subheader("🗺️ Itinerary")
            st.write(final_state["itinerary"])

    # ✅ Advance step
    if step < len(questions):
        # Skip step 4 if num_days already auto-calculated
        if step == 3 and st.session_state.travel_data.get("num_days") is not None:
            st.session_state.step += 2  
        else:
            st.session_state.step += 1

        st.session_state.messages.append(
            {"role": "assistant", "content": questions[st.session_state.step - 1]}
        )

    st.rerun()
