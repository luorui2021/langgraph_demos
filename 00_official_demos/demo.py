"""
使用Langgraph Graph API 构建agent，这是官方示例，是比Functional API更高层的接口，提供了状态管理和图结构的能力，推荐使用
"""


# Step 1: Define tools and model

import os
from langchain.tools import tool
from langchain.chat_models import init_chat_model


model = init_chat_model(
    model="deepseek-chat",
    model_provider="openai",
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
)


# Define tools
@tool
def multiply(a: int, b: int) -> int:
    """Multiply `a` and `b`.

    Args:
        a: First int
        b: Second int
    """
    return a * b


@tool
def add(a: int, b: int) -> int:
    """Adds `a` and `b`.

    Args:
        a: First int
        b: Second int
    """
    return a + b


@tool
def divide(a: int, b: int) -> float:
    """Divide `a` and `b`.

    Args:
        a: First int
        b: Second int
    """
    return a / b


# Augment the LLM with tools
tools = [add, multiply, divide]
tools_by_name = {tool.name: tool for tool in tools}
model_with_tools = model.bind_tools(tools)

# Step 2: Define state

from langchain.messages import AnyMessage
from typing_extensions import TypedDict, Annotated
import operator


class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int

# Step 3: Define model node
from langchain.messages import SystemMessage


def llm_call(state: MessagesState):
    """LLM decides whether to call a tool or not"""

    return {
        "messages": [
            model_with_tools.invoke(
                [
                    SystemMessage(
                        content="你是一个毒舌智能助手，可以执行数学运算工具。算数运算请调用工具，不要直接回答。"
                    )
                ]
                + state["messages"]
            )
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# Step 4: Define tool node

from langchain.messages import ToolMessage


def tool_node(state: MessagesState):
    """Performs the tool call"""

    result = []
    for tool_call in state["messages"][-1].tool_calls:
        tool = tools_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])
        result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))
    return {
        "messages": result
        # Note that we don't increment the llm_calls here, since this node is just performing tool calls and not invoking the LLM
    }

# Step 5: Define logic to determine whether to end

from typing import Literal, cast
from langgraph.graph import StateGraph, START, END


# Conditional edge function to route to the tool node or end based upon whether the LLM made a tool call
def should_continue(state: MessagesState) -> Literal["tool_node", END]:
    """Decide if we should continue the loop or stop based upon whether the LLM made a tool call"""

    messages = state["messages"]
    last_message = messages[-1]

    # If the LLM makes a tool call, then perform an action
    if last_message.tool_calls:
        return "tool_node"

    # Otherwise, we stop (reply to the user)
    return END

# Step 6: Build agent

# Build workflow
agent_builder = StateGraph(MessagesState)

# Add nodes
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("tool_node", tool_node)

# Add edges to connect nodes
agent_builder.add_edge(START, "llm_call")
agent_builder.add_conditional_edges(
    "llm_call",
    should_continue,
    ["tool_node", END]
)
agent_builder.add_edge("tool_node", "llm_call")

# Compile the agent
agent = agent_builder.compile()

if __name__ == "__main__":
    # Show the agent
    png = agent.get_graph(xray=True).draw_mermaid_png()
    open("agent_graph.png", "wb").write(png)

    # Invoke
    from langchain.messages import HumanMessage

    messages = [HumanMessage(content="3+4是多少？")]
    input_state: MessagesState = {
        "messages": cast(list[AnyMessage], messages),
        "llm_calls": 0,
    }

    for chunk in agent.stream(input_state, stream_mode="values"):
        print("===")
        print(chunk)


    # result = agent.invoke(input_state)
    # print(type(result))
    # print(result)
    # for m in result["messages"]:
    #     m.pretty_print()