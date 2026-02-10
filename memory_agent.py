from typing import TypedDict,List, Union
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatOpenAI(model="gpt-5-nano")

class AgentState(TypedDict):
    message: List[Union[HumanMessage, AIMessage]]

def process(state: AgentState) -> AgentState:
    response = llm.invoke(state["message"])
    state["message"].append(AIMessage(content=response.content))    
    print(f"\nAI: {response.content}")
    print(f"Current State: {state['message']}")
    return state

graph = StateGraph(AgentState)
graph.add_node("process_node", process)
graph.add_edge(START, "process_node")   
graph.add_edge("process_node", END)
agent = graph.compile()

conversation_history = []

user_input = input("Enter: ")
while user_input != "exit":    
    conversation_history.append(HumanMessage(content=user_input))
    result = agent.invoke({"message": conversation_history})
    conversation_history = result["message"]  # Update conversation history with the latest state   
    user_input = input("Enter: ")

with open("conversation_history.txt", "w") as file:
    file.write(f"Start of you conversation\n")

    for message in conversation_history:        
        if isinstance(message, HumanMessage):
            file.write(f"Me: {message.content}\n")
        elif isinstance(message, AIMessage):
            file.write(f"AI: {message.content}\n")
            
    file.write(f"End of conversation\n")
    
