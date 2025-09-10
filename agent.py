import os
import json
import re
import difflib
from datetime import datetime
from serpapi import GoogleSearch

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from typing import TypedDict, Dict, Any

# 🔑 API KEYS
SERPAPI_KEY = "e1f02fb6ed1ec6d85d5ecfb06fff448f8115747bc04e49f00024eae55eb67475"
GOOGLE_API_KEY = "AIzaSyDC88kZVTj2Wm9MW73hsXQfmEJ-ZsLNrHU"
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

# 🌍 City → IATA Mapping
city_to_iata = {
    "mumbai": "BOM", "delhi": "DEL", "bangalore": "BLR", "hyderabad": "HYD",
    "chennai": "MAA", "kolkata": "CCU", "goa": "GOI", "ahmedabad": "AMD",
    "pune": "PNQ", "jaipur": "JAI", "kochi": "COK", "trivandrum": "TRV",
    "lucknow": "LKO", "guwahati": "GAU", "varanasi": "VNS", "amritsar": "ATQ",
    "bhubaneswar": "BBI", "indore": "IDR", "nagpur": "NAG",
    "dubai": "DXB", "abu dhabi": "AUH", "doha": "DOH", "riyadh": "RUH",
    "jeddah": "JED", "kuwait": "KWI", "muscat": "MCT", "bahrain": "BAH",
    "new york": "JFK", "newark": "EWR", "los angeles": "LAX", "chicago": "ORD",
    "san francisco": "SFO", "las vegas": "LAS", "washington": "IAD",
    "boston": "BOS", "miami": "MIA", "dallas": "DFW", "atlanta": "ATL",
    "houston": "IAH", "seattle": "SEA", "orlando": "MCO", "denver": "DEN",
    "detroit": "DTW", "philadelphia": "PHL", "phoenix": "PHX",
    "london": "LHR", "paris": "CDG", "frankfurt": "FRA", "munich": "MUC",
    "amsterdam": "AMS", "brussels": "BRU", "zurich": "ZRH", "geneva": "GVA",
    "madrid": "MAD", "barcelona": "BCN", "rome": "FCO", "milan": "MXP",
    "vienna": "VIE", "prague": "PRG", "oslo": "OSL", "stockholm": "ARN",
    "helsinki": "HEL", "copenhagen": "CPH", "istanbul": "IST",
    "tokyo": "HND", "narita": "NRT", "beijing": "PEK", "shanghai": "PVG",
    "hong kong": "HKG", "singapore": "SIN", "bangkok": "BKK",
    "kuala lumpur": "KUL", "jakarta": "CGK", "seoul": "ICN",
    "manila": "MNL", "taipei": "TPE",
    "sydney": "SYD", "melbourne": "MEL", "brisbane": "BNE",
    "auckland": "AKL", "wellington": "WLG", "perth": "PER",
    "johannesburg": "JNB", "cape town": "CPT", "nairobi": "NBO",
    "lagos": "LOS", "cairo": "CAI", "addis ababa": "ADD", "casablanca": "CMN"
}

def get_iata_code(city_name_or_code: str) -> str:
    """Convert city name to IATA code with fuzzy matching."""
    city_key = city_name_or_code.strip().lower()
    if city_key in city_to_iata:
        return city_to_iata[city_key]
    if len(city_name_or_code) == 3 and city_name_or_code.isalpha():
        return city_name_or_code.upper()
    close_matches = difflib.get_close_matches(city_key, city_to_iata.keys(), n=1, cutoff=0.7)
    if close_matches:
        return city_to_iata[close_matches[0]]
    return city_name_or_code.upper()

# 🛫 Flight Search
def fetch_flights(source, destination, departure_date, return_date):
    params = {
        "engine": "google_flights",
        "departure_id": source,
        "arrival_id": destination,
        "outbound_date": str(departure_date),
        "return_date": str(return_date),
        "currency": "INR",
        "hl": "en",
        "api_key": SERPAPI_KEY
    }
    search = GoogleSearch(params)
    return search.get_dict()

def extract_cheapest_flights(flight_data):
    best_flights = flight_data.get("best_flights", [])
    return sorted(best_flights, key=lambda x: x.get("price", float("inf")))[:5]

def format_datetime(iso_string):
    try:
        dt = datetime.strptime(iso_string, "%Y-%m-%d %H:%M")
        return dt.strftime("%b-%d, %Y | %I:%M %p")
    except:
        return "N/A"

# 📊 LangGraph State
class FlightState(TypedDict):
    query: str
    parsed: Dict[str, Any]
    flights: Dict[str, Any]

# 🤖 LangGraph Nodes
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)

def parse_query(state: FlightState) -> FlightState:
    """LLM parses user query into structured JSON."""
    prompt = f"""
    Extract the following from the user query:
    - source city
    - destination city
    - departure_date
    - return_date

    Dates must be in YYYY-MM-DD format.

    User query: {state['query']}
    Return JSON with keys: source, destination, departure_date, return_date
    """
    response = llm.invoke(prompt)
    raw_output = response.content.strip()
    raw_output = re.sub(r"^```json|```$", "", raw_output, flags=re.MULTILINE).strip()
    try:
        state["parsed"] = json.loads(raw_output)
    except:
        state["parsed"] = {}
    return state

def search_flights(state: FlightState) -> FlightState:
    """Fetch flights from SerpAPI after converting to IATA."""
    parsed = state.get("parsed", {})
    source = get_iata_code(parsed.get("source", ""))
    destination = get_iata_code(parsed.get("destination", ""))
    dep = parsed.get("departure_date")
    ret = parsed.get("return_date")

    results = fetch_flights(source, destination, dep, ret)
    state["flights"] = results
    return state

def display_results(state: FlightState) -> FlightState:
    """Show cheapest flights."""
    cheapest = extract_cheapest_flights(state.get("flights", {}))
    print("\n================= ✈️ Cheapest Flights =================")
    if cheapest:
        for idx, flight in enumerate(cheapest, start=1):
            flights_info = flight.get("flights", [{}])
            airline = flights_info[0].get("airline", "Unknown Airline")
            price = flight.get("price", "N/A")
            total_duration = flight.get("total_duration", "N/A")
            departure_time = format_datetime(flights_info[0].get("departure_airport", {}).get("time", ""))
            arrival_time = format_datetime(flights_info[-1].get("arrival_airport", {}).get("time", ""))

            print(f"\nOption {idx}")
            print(f"   Airline   : {airline}")
            print(f"   Price     : {price}")
            print(f"   Duration  : {total_duration} min")
            print(f"   Departure : {departure_time}")
            print(f"   Arrival   : {arrival_time}")
    else:
        print("⚠️ No flight data available.")
    return state

# 🔗 Build LangGraph
graph = StateGraph(FlightState)
graph.add_node("parse_query", parse_query)
graph.add_node("search_flights", search_flights)
graph.add_node("display_results", display_results)

graph.set_entry_point("parse_query")
graph.add_edge("parse_query", "search_flights")
graph.add_edge("search_flights", "display_results")
graph.add_edge("display_results", END)

app = graph.compile()

# 🚀 Run
if __name__ == "__main__":
    print("Welcome to ✈️ Flight Search CLI")
    user_query = input("Enter your flight query: ")
    final_state = app.invoke({"query": user_query})
