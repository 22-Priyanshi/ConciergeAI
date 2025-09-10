import os
import requests
from datetime import datetime
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from typing import TypedDict, Dict, Any

# 🔑 API KEYS
SERPAPI_KEY = os.getenv("SERPAPI_KEY", "e1f02fb6ed1ec6d85d5ecfb06fff448f8115747bc04e49f00024eae55eb67475")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "AIzaSyDC88kZVTj2Wm9MW73hsXQfmEJ-ZsLNrHU")

# ================= #
# Helper Functions
# ================= #
def format_datetime(iso_string):
    try:
        dt = datetime.fromisoformat(iso_string.replace("Z", ""))
        return dt.strftime("%I:%M %p")
    except Exception:
        return "N/A"

def fetch_flights(source, destination, departure_date, return_date=None):
    url = "https://serpapi.com/search"
    params = {
        "engine": "google_flights",
        "departure_id": source,
        "arrival_id": destination,
        "outbound_date": str(departure_date),
        "currency": "INR",
        "hl": "en",
        "api_key": SERPAPI_KEY
    }
    if return_date:
        params["return_date"] = str(return_date)

    response = requests.get(url, params=params)
    data = response.json()

    flights = []
    if "best_flights" in data:
        flights.extend(data["best_flights"])
    if "other_flights" in data:
        flights.extend(data["other_flights"])
    return flights

def extract_all_flights_sorted(flights, source, destination, travel_date):
    results = []
    for f in flights:
        if "flights" not in f or not isinstance(f["flights"], list):
            continue
        legs = f["flights"]

        dep_airport = legs[0].get("departure_airport", {})
        arr_airport = legs[-1].get("arrival_airport", {})

        dep_city = dep_airport.get("id", "")
        arr_city = arr_airport.get("id", "")
        dep_date = dep_airport.get("time", "")

        if not dep_city or not arr_city or not dep_date:
            continue
        if dep_city != source or arr_city != destination:
            continue

        try:
            dep_day = datetime.fromisoformat(dep_date.replace("Z", "")).date()
            req_day = datetime.fromisoformat(travel_date).date()
            if abs((dep_day - req_day).days) > 1:
                continue
        except:
            continue

        airlines = [leg.get("airline", "Unknown") for leg in legs]
        airline = ", ".join(airlines)

        departure_time = format_datetime(dep_airport.get("time", "N/A"))
        arrival_time = format_datetime(arr_airport.get("time", "N/A"))

        # ✅ Extract full airport + city names
        departure_full = f"{dep_airport.get('city', '')} - {dep_airport.get('name', '')}".strip(" -")
        arrival_full = f"{arr_airport.get('city', '')} - {arr_airport.get('name', '')}".strip(" -")

        # ✅ Handle multiple classes (Economy, Business, First, etc.)
        price_options = []
        if "price_details" in f and isinstance(f["price_details"], list):
            price_options = f["price_details"]
        else:
            # fallback if only one price
            price_options = [{"class": f.get("class", "Economy"), "price": f.get("price", "N/A")}]

        for option in price_options:
            flight_class = option.get("class", "Economy")
            price_info = option.get("price", f.get("price", "N/A"))

            if isinstance(price_info, dict):
                price = price_info.get("display", f"{price_info.get('amount', 'N/A')} {price_info.get('currency', '')}")
            else:
                price = price_info

            results.append({
                "airline": airline,
                "price": price,
                "class": flight_class,
                "departure_time": departure_time,
                "arrival_time": arrival_time,
                "departure_airport": departure_full,
                "arrival_airport": arrival_full
            })

    def price_to_int(price):
        if isinstance(price, str):
            digits = "".join([c for c in price if c.isdigit()])
            return int(digits) if digits else 9999999
        return 9999999

    return sorted(results, key=lambda x: price_to_int(x["price"]))

# ================= #
# LangGraph Agent
# ================= #
class FlightState(TypedDict):
    source: str
    destination: str
    departure_date: str
    return_date: str
    flights: Any

llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=GOOGLE_API_KEY)

def ask_trip_details(state: FlightState) -> FlightState:
    state["source"] = input("✈️ From where are you departing? (IATA Code, e.g., JFK): ").upper()
    state["destination"] = input("🌍 Where are you going? (IATA Code, e.g., LHR): ").upper()
    state["departure_date"] = input("📅 What is your departure date? (YYYY-MM-DD): ")
    state["return_date"] = input("📅 Return date (YYYY-MM-DD) or leave blank for one-way: ")
    return state

def search_flights(state: FlightState) -> FlightState:
    print("\n🔍 Searching available flights...\n")
    dep_flights = fetch_flights(
        state["source"],
        state["destination"],
        state["departure_date"],
        state["return_date"] or None
    )
    dep_results = extract_all_flights_sorted(
        dep_flights,
        state["source"],
        state["destination"],
        state["departure_date"]
    )
    state["flights"] = dep_results
    return state

def display_results(state: FlightState) -> FlightState:
    if state["flights"]:
        ret_text = f" → Return {state['return_date']}" if state["return_date"] else ""
        print(f"📌 Available Flights ({state['source']} → {state['destination']} on {state['departure_date']}{ret_text}):\n")
        for f in state["flights"]:
            print(f"✈️ {f['airline']} | 💰 {f['price']} | 🎟️ {f['class']}")
            print(f"   🛫 {f['departure_airport']} at {f['departure_time']}")
            print(f"   🛬 {f['arrival_airport']} at {f['arrival_time']}\n")
    else:
        print("❌ No flights found for your search.")
    return state

# Build LangGraph workflow
graph = StateGraph(FlightState)
graph.add_node("trip_details", ask_trip_details)
graph.add_node("search", search_flights)
graph.add_node("results", display_results)
graph.set_entry_point("trip_details")
graph.add_edge("trip_details", "search")
graph.add_edge("search", "results")
graph.add_edge("results", END)

flight_agent = graph.compile()

if __name__ == "__main__":
    final_state = flight_agent.invoke({})