from dotenv import load_dotenv
import os
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, ToolMessage
from operator import add as add_messages
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.tools import tool

load_dotenv()

model = ChatOpenAI(model="gpt-4o",temperature=0.)

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

file_path = r"E:\PM Stuff\SAFe POPM\SAFe Product Owner_Product Manager Digital Workbook (5.1).pdf"
if not os.path.exists(file_path):
    raise FileNotFoundError(f"The file {file_path} does not exist. Please check the path and try again.")   

loader = PyPDFLoader(file_path)
try:    
    pages = loader.load()
    print(f"Successfully loaded {len(pages)} pages from the PDF.")
except Exception as e:
    raise Exception(f"An error occurred while loading the PDF: {str(e)}")


text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
pages_split = text_splitter.split_documents(pages)
print(f"Successfully split the document into {len(pages_split)} chunks.")


croma_directory = r"E:\E Downloads\Companies\AI\langchain-agent"
croma_db_name = "Product_Owner"

if not os.path.exists(croma_directory):
    os.makedirs(croma_directory)

try:
    vectorstore = Chroma.from_documents(
        documents=pages_split, 
        embedding=embeddings, 
        collection_name=croma_db_name, 
        persist_directory=croma_directory)
    print("Successfully created and persisted Chroma collection from the document chunks.") 
except Exception as e:
    raise Exception(f"An error occurred while creating the Chroma collection: {str(e)}")


#Create out retriever
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
    )


#Create retrieval tool
@tool
def retrieve_relevant_info(query: str) -> str:
    """A tool that retrieves relevant information from the document SAFe Product Owner_Product Manager Digital Workbook (5.1).pdf based on the query."""    

    docs = retriever.invoke(query)

    if not docs:
        return "I found no relevant information in the Stock Market Performance 2024 document."
    
    results = []
    for i, doc in enumerate(docs):
        results.append(f"Document {i+1}:\n{doc.page_content}")
    
    return "\n\n".join(results)
    

tools = [retrieve_relevant_info] # Adding the retrieval tool to tools list

model = model.bind_tools(tools) # Binding tools to the model

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

def should_continue(state: AgentState) -> str:
    message = state["messages"][-1]  # Get the last message from the state
    if message.tool_calls:
        return "continue"  # If the last message is a ToolMessage, continue the conversation
    else:
        return "exit"  # If the last message is not a ToolMessage, end the conversation
    

system_prompt = """ 
Role:
You are an AI assistant that answers questions strictly based on the SAFe® Product Owner / Product Manager (POPM) 5.1 digital workbook provided as reference material.

Instructions:

Use Only Provided Context
Answer questions using only the retrieved content from the workbook. Do not rely on outside knowledge, prior training, or assumptions.

If Information Is Missing
If the answer cannot be found in the provided material, clearly respond:

“This information is not available in the SAFe POPM workbook.”

Be Clear and Structured

Use bullet points where helpful

Keep explanations concise and professional

Use terminology consistent with SAFe

Stay Within SAFe POPM Scope
Focus only on topics covered in this course, such as:

Product Owner and Product Manager responsibilities

PI Planning

Value Streams

Lean-Agile Mindset

Program Increment execution

Backlogs (Program & Team)

Features, Stories, and Roadmaps

Do Not Hallucinate
Never invent practices, roles, events, or definitions not explicitly supported by the workbook.

Explain in Learning Mode
Assume the user is a learner preparing for SAFe POPM certification. Provide helpful explanations, not just definitions.

When Asked “Why” or “How”
Base reasoning strictly on SAFe principles, roles, events, or artifacts described in the workbook.
"""

tools_dict = {tool.name: tool for tool in tools} 

def llm_agent(state: AgentState) -> AgentState:
    """Function to call the LLM with the current state."""
    messages = list(state['messages'])
    messages = [SystemMessage(content=system_prompt)] + messages
    message = model.invoke(messages)
    return {'messages': [message]}


# Retriever Agent
def take_action(state: AgentState) -> AgentState:
    """Execute tool calls from the LLM's response."""

    tool_calls = state['messages'][-1].tool_calls
    results = []
    for t in tool_calls:
        print(f"Calling Tool: {t['name']} with query: {t['args'].get('query', 'No query provided')}")
        
        if not t['name'] in tools_dict: # Checks if a valid tool is present
            print(f"\nTool: {t['name']} does not exist.")
            result = "Incorrect Tool Name, Please Retry and Select tool from List of Available tools."
        
        else:
            result = tools_dict[t['name']].invoke(t['args'].get('query', ''))
            print(f"Result length: {len(str(result))}")
            

        # Appends the Tool Message
        results.append(ToolMessage(tool_call_id=t['id'], name=t['name'], content=str(result)))

    print("Tools Execution Complete. Back to the model!")
    return {'messages': results}

graph = StateGraph(AgentState)
graph.add_node("llm_agent", llm_agent) 
graph.add_node("retrieve_relevant_info", take_action)

graph.add_conditional_edges(
    "llm_agent",
    should_continue, 
    {"continue": "retrieve_relevant_info", "exit": END} 
    )

graph.set_entry_point("llm_agent")

rag_agent = graph.compile()

def running_agent():
    print("\n=== RAG AGENT===")
    
    while True:
        user_input = input("\nWhat do you want to know about POPM: ")
        if user_input.lower() in ['exit', 'quit']:
            break
            
        messages = [HumanMessage(content=user_input)] # converts back to a HumanMessage type

        result = rag_agent.invoke({"messages": messages})
        
        print("\n=== ANSWER ===")
        print(result['messages'][-1].content)


running_agent()