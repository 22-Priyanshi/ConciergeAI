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

    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()

        flights = []
        if "best_flights" in data and data["best_flights"]:
            flights.extend(data["best_flights"])
        if "other_flights" in data and data["other_flights"]:
            flights.extend(data["other_flights"])
        return flights
    except requests.exceptions.RequestException as e:
        print(f"❌ Error fetching flights: {e}")
        return []
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return []

def extract_all_flights_sorted(flights, source, destination, travel_date, relaxed: bool = False):
    results = []
    source = source.upper()
    destination = destination.upper()

    def get_airport_code(airport_dict):
        if not isinstance(airport_dict, dict):
            return ""
        # Try common fields that may contain IATA code
        for key in ["id", "code", "iata_code"]:
            value = airport_dict.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip().upper()
        # Sometimes "id" may look like "New York (JFK)"; try to extract within parentheses
        id_value = airport_dict.get("id")
        if isinstance(id_value, str) and "(" in id_value and ")" in id_value:
            within = id_value[id_value.find("(") + 1:id_value.find(")")]
            if len(within) == 3 and within.isalpha():
                return within.upper()
        return ""

    for f in flights:
        if "flights" not in f or not isinstance(f["flights"], list):
            continue
        legs = f["flights"]

        dep_airport = legs[0].get("departure_airport", {})
        arr_airport = legs[-1].get("arrival_airport", {})

        dep_city = get_airport_code(dep_airport)
        arr_city = get_airport_code(arr_airport)
        dep_date = dep_airport.get("time", "")

        if not dep_city or not arr_city or not dep_date:
            continue

        # ✅ Ensure matching IATA codes; allow substring match if provider returns extra characters
        def matches_iata(expected, actual):
            if expected == actual:
                return True
            return expected in actual or actual in expected

        if not relaxed:
            if not (matches_iata(source, dep_city) and matches_iata(destination, arr_city)):
                continue

        try:
            dep_day = datetime.fromisoformat(dep_date.replace("Z", "")).date()
            req_day = datetime.fromisoformat(travel_date).date()
            # ✅ Allow flights on the same day or later, no strict ±1 day filter
            if not relaxed:
                if dep_day < req_day:
                    continue
        except:
            continue

        airlines = [leg.get("airline", "Unknown") for leg in legs]
        airline = ", ".join(airlines)

        departure_time = format_datetime(dep_airport.get("time", "N/A"))
        arrival_time = format_datetime(arr_airport.get("time", "N/A"))

        departure_full = f"{dep_airport.get('city', '')} - {dep_airport.get('name', '')}".strip(" -")
        arrival_full = f"{arr_airport.get('city', '')} - {arr_airport.get('name', '')}".strip(" -")

        price_options = []
        if "price_details" in f and isinstance(f["price_details"], list):
            price_options = f["price_details"]
        else:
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

def validate_date(date_string):
    try:
        datetime.strptime(date_string, "%Y-%m-%d")
        return True
    except ValueError:
        return False

def validate_iata_code(code):
    return len(code) == 3 and code.isalpha()

def ask_trip_details(state: FlightState) -> FlightState:
    while True:
        source = input("✈️ From where are you departing? (IATA Code, e.g., JFK): ").upper().strip()
        if validate_iata_code(source):
            state["source"] = source
            break
        print("❌ Please enter a valid 3-letter IATA code (e.g., JFK, LHR)")
    
    while True:
        destination = input("🌍 Where are you going? (IATA Code, e.g., LHR): ").upper().strip()
        if validate_iata_code(destination):
            state["destination"] = destination
            break
        print("❌ Please enter a valid 3-letter IATA code (e.g., JFK, LHR)")
    
    while True:
        departure_date = input("📅 What is your departure date? (YYYY-MM-DD): ").strip()
        if validate_date(departure_date):
            state["departure_date"] = departure_date
            break
        print("❌ Please enter a valid date in YYYY-MM-DD format")
    
    while True:
        return_date = input("📅 Return date (YYYY-MM-DD) or leave blank for one-way: ").strip()
        if not return_date or validate_date(return_date):
            state["return_date"] = return_date
            break
        print("❌ Please enter a valid date in YYYY-MM-DD format or leave blank")
    
    return state

def search_flights(state: FlightState) -> FlightState:
    print("\n🔍 Searching available flights...\n")

    # Fetch outbound flights
    print(f"🔍 Searching outbound flights: {state['source']} → {state['destination']} on {state['departure_date']}")
    dep_flights = fetch_flights(
        state["source"],
        state["destination"],
        state["departure_date"]
    )
    dep_results = extract_all_flights_sorted(
        dep_flights,
        state["source"],
        state["destination"],
        state["departure_date"]
    )
    if not dep_results and dep_flights:
        # Retry with relaxed filters
        dep_results = extract_all_flights_sorted(
            dep_flights,
            state["source"],
            state["destination"],
            state["departure_date"],
            relaxed=True
        )

    # Fetch return flights (if any)
    ret_results = []
    if state["return_date"] and state["return_date"].strip():
        print(f"🔍 Searching return flights: {state['destination']} → {state['source']} on {state['return_date']}")
        ret_flights = fetch_flights(
            state["destination"],  # swap
            state["source"],       # swap
            state["return_date"]
        )
        ret_results = extract_all_flights_sorted(
            ret_flights,
            state["destination"],
            state["source"],
            state["return_date"]
        )
        if not ret_results and ret_flights:
            ret_results = extract_all_flights_sorted(
                ret_flights,
                state["destination"],
                state["source"],
                state["return_date"],
                relaxed=True
            )

    state["flights"] = {
        "outbound": dep_results,
        "return": ret_results
    }
    return state


def display_results(state: FlightState) -> FlightState:
    flights = state.get("flights", {})
    dep_results = flights.get("outbound", [])
    ret_results = flights.get("return", [])

    print("=" * 80)
    print("🛫 FLIGHT SEARCH RESULTS")
    print("=" * 80)

    # Outbound flights
    if dep_results:
        print(f"\n📌 OUTBOUND FLIGHTS ({state['source']} → {state['destination']} on {state['departure_date']})")
        print("-" * 60)
        for i, f in enumerate(dep_results[:10], 1):  # Show top 10 results
            print(f"\n{i}. ✈️  {f['airline']}")
            print(f"   💰 Price: {f['price']}")
            print(f"   🎟️  Class: {f['class']}")
            print(f"   🛫 Departure: {f['departure_airport']} at {f['departure_time']}")
            print(f"   🛬 Arrival: {f['arrival_airport']} at {f['arrival_time']}")
    else:
        print(f"\n❌ No outbound flights found for {state['source']} → {state['destination']} on {state['departure_date']}")

    # Return flights
    if state["return_date"] and state["return_date"].strip():
        if ret_results:
            print(f"\n📌 RETURN FLIGHTS ({state['destination']} → {state['source']} on {state['return_date']})")
            print("-" * 60)
            for i, f in enumerate(ret_results[:10], 1):  # Show top 10 results
                print(f"\n{i}. ✈️  {f['airline']}")
                print(f"   💰 Price: {f['price']}")
                print(f"   🎟️  Class: {f['class']}")
                print(f"   🛫 Departure: {f['departure_airport']} at {f['departure_time']}")
                print(f"   🛬 Arrival: {f['arrival_airport']} at {f['arrival_time']}")
        else:
            print(f"\n❌ No return flights found for {state['destination']} → {state['source']} on {state['return_date']}")
    else:
        print("\n📌 One-way trip (no return date specified)")

    print("\n" + "=" * 80)
    print("✅ Search completed!")
    print("=" * 80)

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