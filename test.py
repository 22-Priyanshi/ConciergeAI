import os
import json
import streamlit as st
from datetime import datetime
from serpapi import GoogleSearch
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Any

# 🔑 API KEYS
SERPAPI_KEY = os.getenv("SERPAPI_KEY", "e1f02fb6ed1ec6d85d5ecfb06fff448f8115747bc04e49f00024eae55eb67475")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "AIzaSyDC88kZVTj2Wm9MW73hsXQfmEJ-ZsLNrHU")

# 🌍 City → IATA Mapping
IATA_TO_CITY = {
    "BOM": "Mumbai", "DEL": "Delhi", "BLR": "Bangalore", "HYD": "Hyderabad",
    "MAA": "Chennai", "CCU": "Kolkata", "GOI": "Goa", "AMD": "Ahmedabad",
    "PNQ": "Pune", "JAI": "Jaipur", "COK": "Kochi", "TRV": "Trivandrum",
    "LKO": "Lucknow", "GAU": "Guwahati", "VNS": "Varanasi", "ATQ": "Amritsar",
    "BBI": "Bhubaneswar", "IDR": "Indore", "NAG": "Nagpur",
    
    "DXB": "Dubai", "AUH": "Abu Dhabi", "DOH": "Doha", "RUH": "Riyadh",
    "JED": "Jeddah", "KWI": "Kuwait", "MCT": "Muscat", "BAH": "Bahrain",
    
    "JFK": "New York", "EWR": "Newark", "LAX": "Los Angeles", "ORD": "Chicago",
    "SFO": "San Francisco", "LAS": "Las Vegas", "IAD": "Washington",
    "BOS": "Boston", "MIA": "Miami", "DFW": "Dallas", "ATL": "Atlanta",
    "IAH": "Houston", "SEA": "Seattle", "MCO": "Orlando", "DEN": "Denver",
    "DTW": "Detroit", "PHL": "Philadelphia", "PHX": "Phoenix",
    
    "LHR": "London", "CDG": "Paris", "FRA": "Frankfurt", "MUC": "Munich",
    "AMS": "Amsterdam", "BRU": "Brussels", "ZRH": "Zurich", "GVA": "Geneva",
    "MAD": "Madrid", "BCN": "Barcelona", "FCO": "Rome", "MXP": "Milan",
    "VIE": "Vienna", "PRG": "Prague", "OSL": "Oslo", "ARN": "Stockholm",
    "HEL": "Helsinki", "CPH": "Copenhagen", "IST": "Istanbul",
    
    "HND": "Tokyo", "NRT": "Narita", "PEK": "Beijing", "PVG": "Shanghai",
    "HKG": "Hong Kong", "SIN": "Singapore", "BKK": "Bangkok",
    "KUL": "Kuala Lumpur", "CGK": "Jakarta", "ICN": "Seoul",
    "MNL": "Manila", "TPE": "Taipei",
    
    "SYD": "Sydney", "MEL": "Melbourne", "BNE": "Brisbane",
    "AKL": "Auckland", "WLG": "Wellington", "PER": "Perth",
    
    "JNB": "Johannesburg", "CPT": "Cape Town", "NBO": "Nairobi",
    "LOS": "Lagos", "CAI": "Cairo", "ADD": "Addis Ababa", "CMN": "Casablanca"
}


# ================= #
# Helper functions
# ================= #
def format_datetime(iso_string):
    try:
        dt = datetime.strptime(iso_string, "%Y-%m-%d %H:%M")
        return dt.strftime("%I:%M %p")  # ⏰ Show only time (e.g., 02:20 AM)
    except:
        return "N/A"


def fetch_flights(source, destination, departure_date, return_date, budget):
    # ✅ Map Budget → Cabin
    cabin_map = {
        "Economy": "economy",
        "Standard": "business",
        "Luxury": "first"
    }
    cabin = cabin_map.get(budget, "economy")

    params = {
        "engine": "google_flights",
        "departure_id": source,
        "arrival_id": destination,
        "outbound_date": str(departure_date),
        "return_date": str(return_date),
        "currency": "INR",
        "hl": "en",
        "cabin": cabin,   # ✅ Control flight class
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

    # ✅ return top 3 cheapest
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
# LangGraph Nodes
# ================= #
def flight_node(state: TravelState):
    flights = fetch_flights(
        state["source"],
        state["destination"],
        state["departure_date"],
        state["return_date"],
        state["budget"]  # ✅ budget drives cabin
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
    # ✅ Convert IATA → City
    destination_city = IATA_TO_CITY.get(state["destination"], state["destination"])

    params = {
        "engine": "google_hotels",
        "q": f"hotels in {destination_city}",  # ✅ use city name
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

# ================= #
# LangGraph Workflow
# ================= #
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
# Streamlit UI
# ================= #
st.set_page_config(page_title="🌍 AI Travel Planner", layout="wide")

st.title("🌍 AI Travel Planner")
st.write("Plan your trip with flights, hotels, attractions, and a custom AI itinerary!")

with st.sidebar:
    st.header("✈️ Trip Details")
    source = st.text_input("Departure (IATA Code)", "BOM")
    destination = st.text_input("Destination (IATA Code)", "DEL")
    departure_date = st.date_input("Departure Date")
    return_date = st.date_input("Return Date")
    num_days = st.number_input("Number of Days", min_value=1, value=5)
    travel_theme = st.selectbox("Travel Theme", ["Adventure Trip", "Relaxing Vacation", "Cultural Tour"])
    activity_preferences = st.text_area("Activity Preferences", "hiking, exploring caves, trying local food")
    budget = st.selectbox("Budget", ["Economy", "Standard", "Luxury"])  # ✅ only budget
    hotel_rating = st.selectbox("Hotel Rating", ["3⭐", "4⭐", "5⭐"])
    plan_btn = st.button("🚀 Generate Travel Plan")

if plan_btn:
    user_state = TravelState(
        source=source,
        destination=destination,
        departure_date=str(departure_date),
        return_date=str(return_date),
        num_days=num_days,
        travel_theme=travel_theme,
        activity_preferences=activity_preferences,
        budget=budget,
        hotel_rating=hotel_rating
    )

    with st.spinner("Generating your AI travel plan... ⏳"):
        final_state = app.invoke(user_state)

    # ✅ Dynamic heading based on budget
    heading_map = {
        "Economy": "✈️ Cheapest Economy Flights",
        "Standard": "✈️ Business Class Flights",
        "Luxury": "✈️ First Class Flights"
    }
    st.subheader(heading_map.get(budget, "✈️ Flights"))

    if final_state["flights"]:
        for f in final_state["flights"]:
            airline = f.get("airline", "Unknown")
            price = f.get("price", "N/A")
            departure = f.get("departure_time", "N/A")
            arrival = f.get("arrival_time", "N/A")

            st.markdown(
                f"✈️ **{airline}** | 💰 **{price}** | ⏰ {departure} → {arrival}"
            )
    else:
        st.info("No flights found. Try changing your search details.")

    st.subheader("🏨 Top Hotels")
    if final_state["hotels"]:
        for h in final_state["hotels"]:
            st.markdown(
                f"🏨 **{h.get('name', 'Unknown')}** | 💰 ₹{h.get('price', 'N/A')} "
                f"| ⭐ {h.get('rating', 'N/A')} | 📍 {h.get('address', 'N/A')}"
            )
    else:
        st.write("No hotels found.")


    st.subheader("🗺️ Suggested Itinerary")
    st.write(final_state.get("itinerary", "No itinerary generated"))
