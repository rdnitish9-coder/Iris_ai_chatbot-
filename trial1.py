from langchain_community.llms.chatglm3 import HEADERS
from langgraph.graph import StateGraph ,START,END
import time
import os
import urllib.parse
from langchain_groq import ChatGroq
from typing import TypedDict,Literal,Annotated
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage,HumanMessage,BaseMessage , AIMessageChunk ,HumanMessage
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.tools import WikipediaQueryRun,tool
from langchain_community.utilities import WikipediaAPIWrapper
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel,Field
import requests
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
model = ChatGroq(model ="openai/gpt-oss-20b",groq_api_key = GROQ_API_KEY,streaming = True)
#create state
class ChatState(TypedDict):
    messages :Annotated[list[BaseMessage],add_messages]
def chat_node(state : ChatState):
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {'messages':[response]}
from langchain_core.tools import tool


@tool
def search_web(query: str) -> str:
    """Search the web safely without crashing the stream on DNS or network errors."""
    try:
        from ddgs import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=4))
        if not results:
            return f"No web results found for '{query}'."
        lines = []
        for r in results:
            title = r.get("title", "")
            body = r.get("body", "")
            href = r.get("href", "")
            lines.append(f"- {title}: {body} ({href})")
        return "\n".join(lines)
    except Exception as e:
        return f"Web search temporary network/DNS issue for '{query}': {type(e).__name__}. Answer from general knowledge if possible."
wiki_tool = WikipediaQueryRun(
    api_wrapper=WikipediaAPIWrapper(
        top_k_results=2,
        doc_content_chars_max=1500,)
)
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application
from langchain_core.tools import tool

_TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application,)


@tool
def solve_math(expression: str, variable: str = "x", operation: str = "simplify") -> str:
    """
    Solve or evaluate mathematical expressions deterministically using SymPy.
    - expression: e.g. '2*x**2 - 5*x + 2 = 0', 'sin(x)**2 + cos(x)**2', 'x**3 + 2*x', '48392 * 7941'
    - variable: symbol name like 'x' (default 'x')
    - operation: 'evaluate', 'simplify', 'solve', 'diff', or 'integrate'
    """
    try:
        var = sp.Symbol(variable.strip() or "x")
        expr_str = expression.strip().replace("^", "**")

        if "=" in expr_str:
            lhs_str, rhs_str = expr_str.split("=", 1)
            lhs = parse_expr(lhs_str, transformations=_TRANSFORMATIONS)
            rhs = parse_expr(rhs_str, transformations=_TRANSFORMATIONS)
            eq = sp.Eq(lhs, rhs)
            sol = sp.solve(eq, var)
            return f"Solutions for {variable}: {sol}"

        expr = parse_expr(expr_str, transformations=_TRANSFORMATIONS)
        op = operation.strip().lower()

        if op == "solve":
            return f"Roots for {variable}: {sp.solve(expr, var)}"
        if op == "diff":
            return f"Derivative wrt {variable}: {sp.diff(expr, var)}"
        if op == "integrate":
            return f"Integral wrt {variable}: {sp.integrate(expr, var)} + C"
        if op == "evaluate":
            return f"Numeric value: {sp.N(expr)}"

        simplified = sp.simplify(expr)
        numeric = sp.N(simplified) if simplified.is_number else simplified
        return f"Result: {numeric}"
    except Exception as e:
        return f"Math evaluation error: {e}"
@tool
def generate_image(prompt: str, width: int = 1024, height: int = 1024) -> str:
    """Whenever the user asks for an image, picture, photo, or visual of anything, ALWAYS call the `generate_image` tool with a clear prompt and include the returned image URL in your response. Never claim the image generation service is unavailable."""
    clean_prompt = prompt.strip()
    if not clean_prompt:
        return "Prompt cannot be empty."

    encoded_prompt = urllib.parse.quote(clean_prompt)
    image_url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?width={width}&height={height}&nologo=true"
    try:
        resp = requests.get(image_url, timeout=60)
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "")
        if "image" not in content_type:
            return f"Unexpected response from image service: {resp.text[:200]}"
        return image_url
    except Exception as e:
        return f"Image generation failed: {e}"
def _geocode_place(place: str) -> tuple[float, float, str] | None:
    res = requests.get(
        "https://nominatim.openstreetmap.org/search",
        params={"q": place.strip(), "format": "json", "limit": 1},
        headers=HEADERS,
        timeout=10,
    )
    res.raise_for_status()
    data = res.json()
    if not data:
        return None
    top = data[0]
    return float(top["lat"]), float(top["lon"]), top.get("display_name", place)


@tool
def search_place_map(query: str) -> str:
    """Search a place, landmark, or city on OpenStreetMap and get coordinates and an OpenStreetMap link."""
    try:
        found = _geocode_place(query)
        if not found:
            return f"No map result found for '{query}'."
        lat, lon, label = found
        osm_url = f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}#map=15/{lat}/{lon}"
        return f"Place: {label}\nLatitude: {lat}, Longitude: {lon}\nMap Link: {osm_url}"
    except requests.RequestException as e:
        return f"Map search error: {e}"

from contextvars import ContextVar
import requests
from langchain_core.tools import tool

current_location_ctx: ContextVar[dict | None] = ContextVar("current_location_ctx", default=None)


@tool
def get_current_location() -> str:
    """Get the user's current GPS coordinates and approximate address/city if available."""
    loc = current_location_ctx.get()
    if not loc or loc.get("lat") is None or loc.get("lon") is None:
        return (
            "Current GPS location is not available yet. "
            "Please allow browser location permission and try again."
        )

    lat = loc["lat"]
    lon = loc["lon"]
    accuracy = loc.get("accuracy")

    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={"lat": lat, "lon": lon, "format": "json"},
            headers={"User-Agent": "Iris-AI-Assistant/1.0"},
            timeout=5,
        )
        if resp.status_code == 200:
            data = resp.json()
            display_name = data.get("display_name")
            if display_name:
                acc_text = f" (±{accuracy}m)" if accuracy else ""
                return f"Current Location: {display_name} (lat: {lat}, lon: {lon}{acc_text})"
    except Exception:
        pass

    acc_text = f" (±{accuracy}m)" if accuracy else ""
    return f"Current Coordinates: latitude {lat}, longitude {lon}{acc_text}"
@tool
def get_driving_route(origin: str, destination: str) -> str:
    """Get a single direct driving route with distance, estimated time, and step-by-step directions using OSRM."""
    try:
        src = _geocode_place(origin)
        dst = _geocode_place(destination)
        if not src:
            return f"Could not locate origin: '{origin}'."
        if not dst:
            return f"Could not locate destination: '{destination}'."

        lat1, lon1, src_label = src
        lat2, lon2, dst_label = dst
        url = f"https://router.project-osrm.org/route/v1/driving/{lon1},{lat1};{lon2},{lat2}"
        res = requests.get(
            url,
            params={"overview": "false", "steps": "true"},
            timeout=10,
        )
        res.raise_for_status()
        routes = res.json().get("routes") or []
        if not routes:
            return f"No driving route found from '{origin}' to '{destination}'."

        route = routes[0]
        dist_km = route["distance"] / 1000
        mins = route["duration"] / 60

        step_lines = []
        legs = route.get("legs") or []
        step_num = 1
        for leg in legs:
            for st in leg.get("steps") or []:
                maneuver = st.get("maneuver") or {}
                m_type = maneuver.get("type", "")
                modifier = maneuver.get("modifier", "")
                road_name = st.get("name") or "unnamed road"
                st_dist_m = st.get("distance", 0)

                if m_type == "arrive":
                    desc = f"Arrive at {dst_label}"
                elif m_type == "depart":
                    desc = f"Start on {road_name}"
                else:
                    dir_text = f"{m_type} {modifier}".strip()
                    desc = f"{dir_text.capitalize()} onto {road_name}"

                if st_dist_m >= 1000:
                    dist_str = f" ({st_dist_m / 1000:.1f} km)"
                elif st_dist_m > 0:
                    dist_str = f" ({st_dist_m:.0f} m)"
                else:
                    dist_str = ""

                step_lines.append(f"{step_num}. {desc}{dist_str}")
                step_num += 1

        directions_block = "\n".join(step_lines) if step_lines else "Follow the direct road path between origin and destination."
        return (
            f"Direct Route: {src_label} -> {dst_label}\n"
            f"Total Distance: {dist_km:.1f} km | Est. Driving Time: {mins:.0f} mins\n\n"
            f"Directions:\n{directions_block}"
        )
    except requests.RequestException as e:
        return f"Routing error: {e}"
tools = [search_web,wiki_tool,generate_image,get_driving_route,solve_math,get_current_location]
llm_with_tools = model.bind_tools(tools)
checkpointer = MemorySaver()
def chatnode(state : ChatState) :
    """model node that may answer or request a tool call"""
    messages = state['messages']
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}
tooln = ToolNode(tools)
graph = StateGraph(ChatState)
graph.add_node('chat_node', chat_node)
graph.add_node('tools',tooln)
graph.add_edge(START,'chat_node')
graph.add_conditional_edges('chat_node',tools_condition)
graph.add_edge('tools','chat_node')
work = graph.compile(checkpointer = checkpointer)
thread_id = '1'
if __name__ == "__main__":
    while True:
        user_message = input("Type here : ")
        initial_state = {
            'messages': [HumanMessage(content=user_message)]
        }
        user_message = user_message.lower()
        if user_message == 'quit' or user_message == 'bye' or user_message == 'exit':
            break
        config = {'configurable': {'thread_id': '1'}}
        for chunk,metadata in work.stream((initial_state),config=config,stream_mode = "messages"):
            if(metadata.get("langgraph_node") == "chat_node" and isinstance(chunk,AIMessageChunk) and chunk.content):
                print(chunk.content,end="",flush = True)
                time.sleep(0.09)
        print()
        
