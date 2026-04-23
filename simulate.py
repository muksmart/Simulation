from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph_sdk import get_client
from typing import TypedDict, List, Optional
import re
import os

# ---- State ----
class SimulationState(TypedDict):
    # Inputs from LangSmith dataset
    use_case_id: str
    description: str
    expected_taxonomy_id: str

    # Internal state
    enriched_description: Optional[str]
    chat_history: List[dict]
    turns_taken: int
    done: bool

    # Output back to LangSmith
    predicted_taxonomy_id: Optional[str]

# ---- Clients ----
llm = ChatOpenAI(model="gpt-4o")
classifier_client = get_client(
    url=os.getenv("CLASSIFIER_AGENT_URL"),
    api_key=os.getenv("LANGGRAPH_API_KEY")
)

# ---- Node 1: Enrich vague description ----
async def enrich_description(state: SimulationState):
    """Expands short/vague use case into a realistic IT helpdesk scenario"""
    prompt = f"""You are an IT helpdesk expert.

A use case has been described briefly as:
"{state['description']}"

Expand this into a realistic and specific IT helpdesk scenario 
that a real end-user might face. Include:
- What exactly the user is trying to do
- What error or symptom they are experiencing
- What device or application is involved
- Any recent changes (new laptop, password reset, update, etc.)

Keep it 3-5 sentences. Stay realistic and grounded to the original description."""

    response = llm.invoke(prompt)
    return {
        "enriched_description": response.content,
        "chat_history": [],
        "turns_taken": 0,
        "done": False,
        "predicted_taxonomy_id": None
    }

# ---- Node 2: Simulated User Speaks ----
async def simulate_user_turn(state: SimulationState):
    """Simulated IT helpdesk end-user speaks based on enriched description"""
    system = f"""You are an IT helpdesk end-user reaching out for support.

Your specific issue is:
{state['enriched_description']}

STRICT RULES:
- Start with a vague, high-level complaint on the first message
- Reveal details ONLY when the agent asks specific questions
- Base your answers strictly on the issue described above
- If asked something not covered above, say "I'm not sure about that"
- Keep your messages short and natural, like a real user would type
- Do NOT mention taxonomy IDs, categories, or technical classifications
- Stop responding once the agent assigns a ticket category or taxonomy"""

    history = []
    for m in state["chat_history"]:
        if m["role"] == "user":
            history.append(HumanMessage(content=m["content"]))
        else:
            history.append(AIMessage(content=m["content"]))

    reply = llm.invoke([SystemMessage(content=system), *history])

    return {
        "chat_history": state["chat_history"] + [
            {"role": "user", "content": reply.content}
        ]
    }

# ---- Node 3: Call Classifier Agent ----
async def call_classifier_agent(state: SimulationState):
    """Calls the deployed IT helpdesk taxonomy classifier agent"""
    thread = await classifier_client.threads.create()

    response = await classifier_client.runs.wait(
        thread["thread_id"],
        assistant_id="agent",
        input={"messages": state["chat_history"]}
    )

    agent_message = response["messages"][-1]["content"]

    # Extract taxonomy ID from agent response
    match = re.search(r'TAX_\w+', agent_message)
    predicted = match.group(0) if match else None

    is_done = (
        predicted is not None or
        state["turns_taken"] + 1 >= 6
    )

    return {
        "chat_history": state["chat_history"] + [
            {"role": "assistant", "content": agent_message}
        ],
        "predicted_taxonomy_id": predicted,
        "turns_taken": state["turns_taken"] + 1,
        "done": is_done
    }

# ---- Edge: Loop or Stop ----
def check_if_done(state: SimulationState):
    return "end" if state["done"] else "continue"

# ---- Build Graph ----
builder = StateGraph(SimulationState)

builder.add_node("enrich_description", enrich_description)
builder.add_node("simulate_user_turn", simulate_user_turn)
builder.add_node("call_classifier_agent", call_classifier_agent)

builder.set_entry_point("enrich_description")
builder.add_edge("enrich_description", "simulate_user_turn")
builder.add_edge("simulate_user_turn", "call_classifier_agent")
builder.add_conditional_edges(
    "call_classifier_agent",
    check_if_done,
    {
        "continue": "simulate_user_turn",
        "end": END
    }
)

graph = builder.compile()
