from typing import TypedDict,Annotated, Sequence
from langchain_core.messages import BaseMessage,ToolMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv

load_dotenv()

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

@tool
def add(a:int, b: int):
    """"It is a tool that adds two numbers"""
    return a + b

@tool
def mul(a:int, b: int):
    """"It is a tool that adds two numbers"""
    return a * b

tools = [add,mul] # Adding a tools to tools list

model = ChatOpenAI(model="gpt-4o").bind_tools(tools) # Binding tools to the model

def use_model(state: AgentState) -> AgentState:
    system_message = SystemMessage(content="You are an AI assistant that can use tools to answer questions.")
    response = model.invoke([system_message] + state["messages"])
    return {"messages": response} # Adding the model response to the state messages


def continue_conversation(state: AgentState):
    message = state["messages"][-1]  # Get the last message from the state
    if message.tool_calls:
        return "continue"  # If the last message is a ToolMessage, continue the conversation
    else:
        return "exit"  # If the last message is not a ToolMessage, end the conversation
    
graph = StateGraph(AgentState)
graph.add_node("use_model", use_model)
tool_node = ToolNode(tools=tools)
graph.add_node("tools",tool_node)

graph.set_entry_point("use_model")
graph.add_edge("tools", "use_model") # Connect Tools back to model for continued conversation

graph.add_conditional_edges(
    "use_model", 
    continue_conversation, 
    {"continue": "tools", 
     "exit": END}
     )

agent = graph.compile()

def print_messages(stream):
    for s in stream:
        msg = s["messages"][-1]
        if isinstance(msg, tuple):
            print(msg)
        else:
            msg.pretty_print()

user_input = {"messages": [("user", "Add 2 + 3 and then multiply by 2 ")]}
print_messages(agent.stream(user_input,stream_mode="values"))