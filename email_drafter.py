# ---------- Imports ----------
from typing import Annotated, Sequence, TypedDict
from dotenv import load_dotenv

# Message types used in conversations
from langchain_core.messages import (
    BaseMessage, HumanMessage, AIMessage, ToolMessage, SystemMessage
)

# OpenAI model wrapper
from langchain_openai import ChatOpenAI

# Tool decorator to register functions as usable tools
from langchain_core.tools import tool

# Utility to automatically append new messages to state
from langgraph.graph.message import add_messages

# LangGraph core components
from langgraph.graph import StateGraph, END

# Prebuilt node that executes tools
from langgraph.prebuilt import ToolNode


# Load API keys and environment variables
load_dotenv()


# ---------- Agent State ----------
class AgentState(TypedDict):
    # Stores full conversation history
    messages: Annotated[Sequence[BaseMessage], add_messages]


# Global variable that holds the current email draft
document_content = ""


# ---------- Tools ----------
@tool
def write_email(content: str) -> str:
    """Tool that updates the email draft with new content."""
    global document_content
    document_content = content + "\n"
    return f"Email current content updated.\n\n{document_content}"


@tool
def save_email(filename: str) -> str:
    """Tool that saves the current email draft to a text file."""
    global document_content

    # Ensure filename ends with .txt
    if not filename.endswith(".txt"):
        filename += ".txt"

    try:
        with open(filename, "w") as file:
            file.write(document_content)

        print(f"📁 Email content saved to {filename}")
        return f"Email content saved to {filename}"

    except Exception as e:
        return f"An error occurred while saving the email: {str(e)}"


# Register tools so the model can use them
tools = [write_email, save_email]


# Bind tools to the model so it can call them
model = ChatOpenAI(model="gpt-4o").bind_tools(tools)


# ---------- Model Node ----------
def use_model(state: AgentState) -> AgentState:
    """Node that sends messages to the model and gets a response."""

    system_message = SystemMessage(content=f"""
You are an AI assistant that helps draft and save emails.

- To update the email, use the tool 'write_email'
- To save the email, use the tool 'save_email'
- Always show the full current email after writing
- Confirm when the email is saved

Current document content:
{document_content}
""")

    # First interaction
    if not state["messages"]:
        user_message = HumanMessage(content="I am ready to draft an email. What would you like to do first?")
    else:
        user_message = HumanMessage(content=input("What would you like to do next? "))

    # Combine system + conversation history
    all_messages = [system_message] + list(state["messages"]) + [user_message]

    # Call the model
    response = model.invoke(all_messages)

    print(f"\n🤖 AI: {response.content}")

    # Show tool usage if model requested any
    if hasattr(response, "tool_calls") and response.tool_calls:
        print(f"🔧 USING TOOLS: {[tc['name'] for tc in response.tool_calls]}")

    # Return updated message history
    return {"messages": list(state["messages"]) + [user_message, response]}


# ---------- Flow Control ----------
def should_continue(state: AgentState) -> str:
    """Decide whether to keep chatting or stop after saving."""

    for message in reversed(state["messages"]):
        if isinstance(message, ToolMessage) and "saved" in message.content.lower():
            return "end"

    return "continue"


def print_messages(messages):
    """Print recent tool results nicely."""
    for message in messages[-3:]:
        if isinstance(message, ToolMessage):
            print(f"\n🛠️ TOOL RESULT: {message.content}")


# ---------- Build Graph ----------
graph = StateGraph(AgentState)

# Nodes
graph.add_node("use_model", use_model)
graph.add_node("tools", ToolNode(tools=tools))

# Flow
graph.set_entry_point("use_model")
graph.add_edge("use_model", "tools")

graph.add_conditional_edges(
    "tools",
    should_continue,
    {"continue": "use_model", "end": END}
)

# Compile graph
app = graph.compile()


# ---------- Run Agent ----------
def run_document_agent():
    print("\n===== EMAIL DRAFTER AGENT =====")

    state = {"messages": []}

    for step in app.stream(state, stream_mode="values"):
        if "messages" in step:
            print_messages(step["messages"])

    print("\n===== DRAFTER FINISHED =====")


# Start program
if __name__ == "__main__":
    run_document_agent()