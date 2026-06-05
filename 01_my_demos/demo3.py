"""
LangGraph context_schema 多用户客服机器人 CLI 演示
====================================================

功能说明
--------
演示 LangGraph 的 context_schema 机制 —— 将不可变的用户元数据（会员等级、
用户 ID 等）与可变的对话历史（MessagesState）分离。

核心概念
--------
┌─────────────────────────────────────────────────────────┐
│                    StateGraph                           │
│  ┌──────────────┐          ┌──────────────────────┐    │
│  │   State      │          │      Context          │    │
│  │ (可变/持久化) │          │   (不可变/临时传入)    │    │
│  │              │          │                      │    │
│  │ messages:    │          │ user_id: "alice"     │    │
│  │   [HumanMsg, │          │ user_name: "Alice"   │    │
│  │    AIMsg,    │          │ membership_level:    │    │
│  │    ...]      │          │   "vip"              │    │
│  └──────┬───────┘          └──────────┬───────────┘    │
│         │                             │                │
│         ▼                             ▼                │
│  chat_node(state, runtime)                             │
│    runtime.context.membership_level → 决定回复风格      │
└─────────────────────────────────────────────────────────┘

使用方式
--------
1. 启动后选择用户身份（预设 3 个：VIP Alice / 普通 Bob / 新用户 Charlie）
2. 输入文本自由对话，LLM 根据会员等级自动切换语气
3. 输入 `switch` 随时切换用户身份，展示 context 的灵活替换
4. 输入 `exit` 退出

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
from dataclasses import dataclass

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime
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

# 代理设置（同 demo2）
_http_client = httpx.Client(
    proxy="http://127.0.0.1:13128",
    verify=False,
)

# ===========================
# LangChain ChatOpenAI 客户端
# ===========================
llm = ChatOpenAI(
    api_key=SecretStr(API_KEY),
    base_url=BASE_URL,
    model=MODEL,
    max_completion_tokens=1024,
    temperature=1.0,
    http_client=_http_client,
)

# ===========================
# 定义 Context Schema — 不可变的用户元数据
# ===========================
@dataclass
class UserContext:
    """每次调用 graph 时传入的用户上下文，节点中只读访问。

    Context 与 State 的核心区别：
    - State 会被 checkpoint 持久化（对话历史跨轮保留）
    - Context 每次调用都需要重新传入（不持久化）
    """
    user_id: str
    user_name: str
    membership_level: str  # "vip" | "regular" | "new"


# ===========================
# 预设用户身份
# ===========================
PRESET_USERS: list[UserContext] = [
    UserContext(user_id="u_001", user_name="Alice", membership_level="vip"),
    UserContext(user_id="u_002", user_name="Bob",   membership_level="regular"),
    UserContext(user_id="u_003", user_name="Charlie", membership_level="new"),
]

# 会员等级对应的昵称和图标
LEVEL_LABEL: dict[str, str] = {
    "vip":     "👑 VIP",
    "regular": "⭐ 普通会员",
    "new":     "🆕 新用户",
}


def build_system_prompt(ctx: UserContext) -> SystemMessage:
    """根据用户上下文动态生成 System Prompt。

    这是 context_schema 的核心价值：同一个节点函数，
    通过只读的 runtime.context 获得不同的行为。
    """
    templates = {
        "vip": (
            f"你是一个高端客服AI。当前用户是 {ctx.user_name}（VIP 会员）。"
            "请使用非常恭敬、热情的语气回复，称呼对方为「尊敬的VIP会员{ctx.user_name}」。"
            "回复中可以适当使用敬语，让 VIP 用户感受到尊贵待遇。"
            "用中文回答，简洁但不失礼貌。"
        ),
        "regular": (
            f"你是一个标准客服AI。当前用户是 {ctx.user_name}（普通会员）。"
            "请使用友好、专业的语气回复。称呼对方为「{ctx.user_name}」即可。"
            "用中文回答，简洁清晰。"
        ),
        "new": (
            f"你是一个新用户引导AI。当前用户是 {ctx.user_name}，刚刚注册。"
            f"请用热情欢迎的语气回复，称呼对方为「{ctx.user_name}」。"
            "在回复的结尾可以适当邀请对方升级为 VIP 会员，享受更多服务。"
            "用中文回答，友好但不啰嗦。"
        ),
    }
    content = templates.get(ctx.membership_level, templates["regular"])
    return SystemMessage(content=content)


# ===========================
# 定义节点 —— 通过 Runtime[UserContext] 访问 context
# ===========================
def chat_node(state: MessagesState, runtime: Runtime[UserContext]) -> MessagesState:
    """调用 LLM 并返回 AI 回复。

    关键：通过 runtime 参数访问 context（第 2 个参数自动注入）。
    runtime.context 的类型由 StateGraph 的 context_schema 泛型参数决定。
    """
    ctx = runtime.context
    messages = state["messages"]

    # 动态构造 system prompt 并插入消息列表最前面
    system_msg = build_system_prompt(ctx)
    full_messages = [system_msg] + list(messages)

    response = llm.invoke(full_messages)
    return {"messages": [response]}


# ===========================
# 构建 LangGraph 图 —— 声明 context_schema
# ===========================
graph = (
    StateGraph(state_schema=MessagesState, context_schema=UserContext)
    .add_node("chat", chat_node)
    .add_edge(START, "chat")
    # 无需显式 .add_edge("chat", END)
    # 当一个节点没有出边时，执行完毕后自动回到 END
    .compile(checkpointer=InMemorySaver(), name="MultiUserChat")
)


# ===========================
# 获取模型回复（流式输出 + Context 传入）
# ===========================
def get_response(
    user_input: str,
    thread_config: RunnableConfig,
    user_ctx: UserContext,
) -> str:
    """将用户消息和 context 一并传入 graph.stream()"""
    try:
        print("\033[91mAI:\033[0m ", end="", flush=True)
        full_reply: list[str] = []

        for chunk, metadata in graph.stream(
            {"messages": [HumanMessage(content=user_input)]},
            thread_config,
            context=user_ctx,            # ← 通过 context= 传入
            stream_mode="messages",
        ):
            if isinstance(chunk, AIMessage) and chunk.content:
                delta = chunk.content
                print(delta, end="", flush=True)
                full_reply.append(delta)
        print()
        return "".join(full_reply)
    except Exception as e:
        print("请求出错:", e)
        return ""


# ===========================
# 命令行交互
# ===========================
def choose_user() -> UserContext:
    """用户选择身份"""
    print("\n=== 请选择用户身份 ===\n")
    for i, u in enumerate(PRESET_USERS, 1):
        print(f"  [{i}] {u.user_name} — {LEVEL_LABEL[u.membership_level]}")
    print()
    while True:
        choice = input("请输入编号 (1/2/3): ").strip()
        if choice in ("1", "2", "3"):
            return PRESET_USERS[int(choice) - 1]
        print("无效输入，请输入 1、2 或 3。")


def print_header(user_ctx: UserContext):
    """打印当前用户信息"""
    label = LEVEL_LABEL[user_ctx.membership_level]
    print(f"\n{'=' * 50}")
    print(f"  当前用户: {user_ctx.user_name} ({label})")
    print(f"  用户 ID : {user_ctx.user_id}")
    print(f"{'=' * 50}\n")
    print("输入文本开始对话，输入 'switch' 切换用户，'exit' 退出\n")


def main():
    print("\n╔══════════════════════════════════════╗")
    print("║  context_schema 多用户客服机器人演示 ║")
    print("╚══════════════════════════════════════╝")
    print()
    print("本演示展示 LangGraph 的 context_schema 机制：")
    print("  • State (MessagesState)  — 可变的对话历史（持久化）")
    print("  • Context (UserContext)  — 不可变的用户元数据（临时传入）")
    print()

    user_ctx = choose_user()
    print_header(user_ctx)

    # 每个用户独立 thread_id，保证切换回来时对话历史保留
    thread_config: RunnableConfig = {
        "configurable": {"thread_id": f"demo3-{user_ctx.user_id}"}
    }

    while True:
        user_input = prompt(
            HTML(f"<ansicyan>{user_ctx.user_name}</ansicyan>: ")
        ).strip()
        if not user_input:
            continue
        if user_input.lower() == "exit":
            break
        if user_input.lower() == "switch":
            # 切换用户：选择新身份，更新 thread_config（新用户独立历史）
            user_ctx = choose_user()
            print_header(user_ctx)
            thread_config = {
                "configurable": {"thread_id": f"demo3-{user_ctx.user_id}"}
            }
            continue

        reply = get_response(user_input, thread_config, user_ctx)
        print()


if __name__ == "__main__":
    main()
