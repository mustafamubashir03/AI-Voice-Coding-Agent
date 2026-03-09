import subprocess
from typing import Annotated, TypedDict
from langchain_core.messages import SystemMessage
from langchain_core.messages.tool import tool_call
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.tool_node import tools_condition
from dotenv import load_dotenv
import os
load_dotenv()

@tool
def run_command(command:str):
        """
        Executes a shell command on the user's machine
        and returns the output.
        """
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True
        )
        return result.stdout
tools = [run_command]
tool_node = ToolNode(tools=tools)
class State(TypedDict):
    messages: Annotated[list, add_messages]

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
llm_with_tools = llm.bind_tools(tools=tools)


def chatbot(state: State):
    message = llm_with_tools.invoke(state["messages"])
    return {"messages": [message]}




graph_builder = StateGraph(State)

graph_builder.add_node("chatbot",chatbot)
graph_builder.add_node("tools",tool_node)


graph_builder.add_edge(START,"chatbot")
graph_builder.add_conditional_edges("chatbot",tools_condition)
graph_builder.add_edge("tools","chatbot")
graph_builder.add_edge("chatbot",END)


def create_checkpointed_graph(checkpointer):
    return graph_builder.compile(checkpointer=checkpointer)
