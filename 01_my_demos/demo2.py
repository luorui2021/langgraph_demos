"""
LangGraph 多轮对话 CLI 演示程序（InMemorySaver 在同一 thread_id 下持久化消息历史）
====================================================

功能说明
--------
基于 LangGraph 的 StateGraph + InMemorySaver 实现多轮连续对话。
通过 graph.stream(stream_mode="messages") 实现端到端流式输出。

核心机制 (Auto-Streaming)
-------------------------
节点中使用 llm.invoke() 看似是非流式调用，但当 LangGraph 检测到
上层使用 stream_mode="messages" 时，会自动将 invoke 切换为内部
流式模式，向 DeepSeek API 发送 SSE (Server-Sent Events) 请求，
逐 token 接收响应并通过回调系统实时产出 AIMessageChunk。

流程图
------
graph.stream(stream_mode="messages")
  └─ chat_node() 中 llm.invoke(messages)
       └─ LangChain 自动切换到内部流式模式
            └─ SSE 请求 → DeepSeek API
                 └─ 逐 token → on_llm_new_token 回调
                      └─ LangGraph 包装为 AIMessageChunk yield

关键特性
--------
- 多轮对话: InMemorySaver 在同一 thread_id 下持久化消息历史
- 流式输出: 终端逐 token 打印，用户体验流畅
- 透明切换: 节点代码统一用 invoke，框架自动适配流式/非流式
- 代理支持: 通过自定义 httpx.Client 支持 HTTP/SOCKS5 代理

依赖
----
- langchain-openai
- langgraph
- langchain-core
- prompt-toolkit
- httpx
- pydantic

环境变量
--------
DEEPSEEK_API_KEY: DeepSeek API 密钥
"""

import os
import httpx
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.runnables import RunnableConfig
from prompt_toolkit import prompt
from prompt_toolkit.formatted_text import HTML
from pydantic import SecretStr

# ===========================
# 配置部分
# ===========================
API_KEY = os.environ.get("DEEPSEEK_API_KEY", "api_key_not_set")
BASE_URL = "https://api.deepseek.com/v1"
MODEL = "deepseek-chat"

# 代理设置(通过自定义httpx客户端实现，支持HTTP或SOCKS5)，并且忽略 SSL 验证
_http_client = httpx.Client(
    proxy="http://127.0.0.1:13128",
    verify=False,
)

# ===========================
# LangChain ChatOpenAI 客户端（含代理，忽略 SSL 验证）
# ===========================
llm = ChatOpenAI(
    api_key=SecretStr(API_KEY),
    base_url=BASE_URL,
    model=MODEL,
    max_completion_tokens=1024,
    temperature=1.0,
    http_client=_http_client
)

# ===========================
# 系统提示词
# ===========================
SYSTEM_PROMPT = SystemMessage(content="你是一个友好的AI助手，喜欢用中文回答问题。")


# ===========================
# 定义 LangGraph 节点
# ===========================
def chat_node(state: MessagesState) -> dict:
    """调用 LLM 并返回 AI 回复消息"""
    messages = state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


# ===========================
# 构建 LangGraph 图
# ===========================
builder = StateGraph(MessagesState)
builder.add_node("chat", chat_node)
builder.add_edge(START, "chat")

# 使用 InMemorySaver 保存单次运行期间的聊天记录
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

# 画出图结构（可选）
png = graph.get_graph(xray=True).draw_mermaid_png()
open("agent_graph.png", "wb").write(png)


# ===========================
# 获取模型回复（流式输出）
# ===========================
def get_response(user_input: str, thread_config: RunnableConfig):
    """将用户消息传入 stream，一次性完成输入追加和 AI 回复生成"""
    try:
        print("\033[91mAI:\033[0m ", end="", flush=True)
        full_reply = []

        # 直接把 HumanMessage 作为输入传给 stream
        # graph 会先追加输入，再执行 chat_node，然后自动保存 checkpoint
        for chunk, metadata in graph.stream(
            {"messages": [HumanMessage(content=user_input)]},
            thread_config,
            stream_mode="messages",
        ):
            # stream_mode="messages" 会产出所有消息（含输入），只取 AIMessage
            if isinstance(chunk, AIMessage) and chunk.content:
                delta = chunk.content
                print(delta, end="", flush=True)
                full_reply.append(delta)
        print()  # 换行
        return "".join(full_reply)
    except Exception as e:
        print("请求出错:", e)
        return ""


# ===========================
# 命令行交互
# ===========================
def main():
    print("=== 欢迎使用连续对话 CLI（InMemorySaver 版）===")
    print("输入 'exit' 退出程序\n")

    # 使用固定的 thread_id，同一运行期间共享聊天记录
    thread_config: RunnableConfig = {"configurable": {"thread_id": "demo2-session"}}

    # 初始化会话：写入系统提示词
    graph.update_state(config=thread_config, values={"messages": [SYSTEM_PROMPT]})

    while True:
        user_input = prompt(HTML("<ansired>你:</ansired> ")).strip()
        if not user_input:
            continue
        if user_input.lower() == "exit":
            break

        reply = get_response(user_input, thread_config)
        print()


if __name__ == "__main__":
    main()
