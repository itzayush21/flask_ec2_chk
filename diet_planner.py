import os, json, requests
from typing import Literal
from dotenv import load_dotenv

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.runnables import RunnableConfig
import markdown


# === Load Environment Variables ===
load_dotenv()

GROQ_API_KEY = os.getenv('GROQ_API_KEY')

MessagesState = dict  # {"messages": [...]}

# ===================== LLM CALL =====================

def run_groq(prompt: str, system_prompt: str = "You are helpful.") -> str:
    if not GROQ_API_KEY:
        return "[Groq API Error] Missing API Key"
    try:
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": "gemma2-9b-it",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.7,
                "top_p": 0.9,
                "max_tokens": 2048
            },
            timeout=12
        )
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"[Groq API Error] {str(e)}"

# ===================== AGENT =====================

class DietPlannerAgent:
    def __init__(self):
        self.memory = MemorySaver()

    def model_node(self, state: MessagesState) -> MessagesState:
        messages = state["messages"]
        user_msg = messages[-1].content if messages else "Plan a diet"

        context = "\n".join([msg.content for msg in messages if isinstance(msg, (SystemMessage, HumanMessage))])

        system_prompt = (
            "You are a personalized diet planner. "
            "Based on the user's age, lifestyle, health conditions, cuisine preference, and goals "
            "(like weight loss, heart health, bodybuilding, or balanced nutrition), "
            "create a detailed **day-wise or meal-wise diet plan**. "
            "Include breakfast, lunch, snacks, and dinner with approximate portion sizes. "
            "Suggest variety, practical Indian/International options, and balance nutrition. "
            "Ensure recommendations are feasible and avoid repetition. "
            "Keep responses clear and structured in markdown. "
            "Try to complete the answer in 2048 token length."
        )

        prompt = f"{context}\n\nUser Request: {user_msg}"
        reply = run_groq(prompt, system_prompt)
        return {"messages": messages + [AIMessage(content=reply)]}

    def __call__(self):
        graph = StateGraph(MessagesState)
        graph.add_node("diet_agent", self.model_node)

        graph.set_entry_point("diet_agent")
        graph.add_edge("diet_agent", END)

        return graph.compile(checkpointer=self.memory)

# ===================== CHAT ENTRY =====================

diet_app = DietPlannerAgent()()
chat_sessions = {}
HARD_CODED_SESSION = "diet_session_1"

def diet_reply(user_message: str) -> str:
    system = SystemMessage(content="You help plan healthy diet plans with structured meal schedules.")
    user = HumanMessage(content=user_message)

    if HARD_CODED_SESSION not in chat_sessions:
        chat_sessions[HARD_CODED_SESSION] = [system, user]
    else:
        chat_sessions[HARD_CODED_SESSION].append(user)

    config = RunnableConfig(configurable={"thread_id": HARD_CODED_SESSION})
    result = diet_app.invoke({"messages": chat_sessions[HARD_CODED_SESSION]}, config=config)

    response_msg = result["messages"][-1]
    chat_sessions[HARD_CODED_SESSION].append(response_msg)

    print(f"🧠 Context:\n{[msg.content for msg in chat_sessions[HARD_CODED_SESSION]]}")
    print(f"✅ Response:\n{response_msg.content}")
    return response_msg.content

# ===================== TEST RUN =====================

def generate_diet_plan_from_prompt(prompt):
    reply = diet_reply(prompt)
    if not reply:
        return "Sorry, I couldn't generate a diet plan based on your request. Please try again with a different prompt."
    
    return reply
