# Type support for defining structured state
from typing import TypedDict, List

# LangGraph components to build a simple AI workflow
from langgraph.graph import StateGraph, START, END

# Message format used to communicate with the LLM
from langchain_core.messages import HumanMessage

# OpenAI chat model integration
from langchain_openai import ChatOpenAI

# Loads environment variables (like API keys) from .env file
from dotenv import load_dotenv


# Load API keys and config values into environment variables
load_dotenv()


# Define the structure of the state that flows through the graph
class AgentState(TypedDict):
    # A list of messages sent to the LLM
    message: List[HumanMessage]


# Initialize the language model
# Using a low-cost model version
llm = ChatOpenAI(model="gpt-5-nano")


# This function is a node in the LangGraph workflow
# It sends user messages to the model and prints the response
def process(state: AgentState) -> AgentState:
    # Call the LLM with the conversation messages
    response = llm.invoke(state["message"])

    # Display the AI response in the terminal
    print(f"\nAI: {response.content}")

    # Return the same state (no memory stored yet)
    return state


# Create a graph that uses AgentState as shared memory
graph = StateGraph(AgentState)

# Add a processing node that runs the LLM
graph.add_node("process_node", process)

# Define execution flow: START → process_node → END
graph.add_edge(START, "process_node")
graph.add_edge("process_node", END)

# Compile the graph into a runnable agent
agent = graph.compile()


# Keep chatting until the user types "exit"
user_input = input("Enter: ")

while user_input.lower() != "exit":
    # Send the user message into the agent
    agent.invoke({
        "message": [HumanMessage(content=user_input)]
    })

    # Ask for the next input
    user_input = input("Enter: ")
