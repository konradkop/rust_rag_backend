import os
from typing import Annotated, Sequence, TypedDict, List, Union
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from huggingface_utils import hugembeddings
from db_embed_search import retrieve_chunks
import re

load_dotenv()

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


@tool
def add(a: int, b:int):
    '''Add two numbers'''
    return a + b
@tool
def multiply(a: int, b: int):
    """Multiply two numbers"""
    return a * b
@tool
def subtract(a: int, b: int):
    """Subtract two numbers"""
    return a - b

tools = [add, multiply, subtract]
model = ChatOllama(model="llama3.1", keep_alive="-1" )
tool_model = ChatOllama(model="llama3.1", keep_alive="-1").bind_tools(tools)

def model_call(state: AgentState) -> AgentState:
    system_prompt = SystemMessage(content="""You are a helpful Rust documentation assistant. 
Do NOT output JSON unless explicitly asked.
Do NOT invent function names or APIs.
Answer in natural language only.""")
    response = model.invoke([system_prompt] + state['messages'])
    return {'messages': [response]}

def tool_agent(state: AgentState) -> AgentState:
    system_prompt = SystemMessage(content="""
    You are a precise math tool assistant.

    - Use tools whenever possible
    - Only use arithmetic tools provided
    - Do not explain unless asked
    """)
    print("TOOL WAS CALLED")
    response = tool_model.invoke([system_prompt] + state["messages"])
    return {"messages": [response]}

def should_continue_tools(state: AgentState):
    return "continue" if state["messages"][-1].tool_calls else "end"

def route_query(state: AgentState):
    text = state["messages"][-1].content.lower()

    # -------------------------
    # 1. HARD BLOCK RULES (always deterministic)
    # -------------------------
    blocked_keywords = [
        "javascript", "js", "typescript",
        "c++", "cpp", "python", "java",
        "go", "ruby"
    ]

    mentions_other_language = any(lang in text for lang in blocked_keywords)
    mentions_rust = "rust" in text

    if mentions_other_language and not mentions_rust:
        return "blocked"

    # -------------------------
    # 2. STRONG MATH SIGNAL (deterministic fast path)
    # -------------------------
    math_pattern = r"\b\d+\s*[\+\-\*\/]\s*\d+\b"
    math_words = ["plus", "minus", "times", "divided by", "add", "subtract", "multiply", "divide"]

    if re.search(math_pattern, text) or any(w in text for w in math_words):
        return "tools"

    # -------------------------
    # 3. LLM FALLBACK (semantic classification)
    # -------------------------
    prompt = SystemMessage(content="""
    Classify the query into exactly one category:

    - rag → Rust documentation questions
    - tools → arithmetic or math questions
    - blocked → other programming languages

    Return only one word.
    """)


    result = model.invoke([
        prompt,
        HumanMessage(content=text)
    ])

    raw = result.content.strip().lower()

    if "rag" in raw or "rust" in raw:
        return "rag"
    elif "tool" in raw or "math" in raw:
        return "tools"
    elif "block" in raw or "other language" in raw:
        return "blocked"

    return "rag"


def blocked_node(state: AgentState):
    return {
        "messages": [
            SystemMessage(content="This assistant only supports Rust-related questions.")
        ]
    }



def run_agent(user_input: str):
    query_embedding = hugembeddings.embed_query(user_input)

    results = retrieve_chunks(query_embedding, k=5)

    context = "\n\n---\n\n".join(
        f"Source: {url}\nSection: {section}\n{content}"
        for content, url, section in results
    )
    response = rag_graph.invoke({
        "messages": [
            SystemMessage(content=f"""Context: {context}"""),
            HumanMessage(content=user_input)
        ]
    })
    sources = []
    context_parts = []

    for content, url, section in results:
        context_parts.append(
            f"Source: {url}\nSection: {section}\n{content}"
        )
        sources.append(url)


    context = "\n\n---\n\n".join(context_parts)
    unique_sources = list(set(sources))

    return {
        "answer": response["messages"][-1].content,
        "sources": unique_sources
    }




# Creating the graph
graph = StateGraph(AgentState) 
graph.add_node("router", lambda s: s)
graph.add_node("blocked", blocked_node)
graph.add_node("our_agent", model_call)

graph.add_node("tool_agent", tool_agent)

graph.add_node("tools", ToolNode(tools=tools))

# Router blocks requests about other languages
graph.add_edge(START, "router")

graph.add_conditional_edges(
    "router",
    route_query,
    {
        "rag": "our_agent",
        "blocked": "blocked",
        "tools": "tool_agent"
    }
)

graph.add_edge("blocked", END)

graph.add_conditional_edges(
    "tool_agent",
    should_continue_tools,
    {
        "continue": "tools",
        "end": END
    }
)

graph.add_edge("tools", "tool_agent")
graph.add_edge("our_agent", END)

rag_graph  = graph.compile()

# Generates a quick image of the langraph, it helps me
graph_img = rag_graph.get_graph().draw_mermaid_png()

with open("graph.png", "wb") as f:
    f.write(graph_img)