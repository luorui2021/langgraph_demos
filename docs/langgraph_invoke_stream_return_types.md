# LangGraph `agent.invoke` 与 `agent.stream` 返回类型完全指南

> 调用编译好的图之后，你拿到的是什么？本文详解 `invoke` 和 `stream` 的返回值类型、`stream_mode` 模式及选择建议。

---

## 快速对照

```python
# invoke → 一次性拿到最终状态
result = agent.invoke(input_state)  # → dict (完整状态)

# stream → 逐步产出事件
for chunk in agent.stream(input_state, stream_mode="values"):
    print(chunk)  # 每步产出一个 dict/元组
```

---

## 1. `agent.invoke(input)` — 最终完整状态

```python
result = agent.invoke(input_state)
# 返回: dict
# 示例: {
#     'messages': [HumanMessage, AIMessage, ToolMessage, AIMessage],
#     'llm_calls': 2
# }
```

| 特性 | 说明 |
|------|------|
| **返回类型** | `dict`，结构与 State schema 一致 |
| **执行方式** | 同步阻塞，直到图抵达 `END` |
| **返回值** | 图运行结束后的**最终完整状态** |
| **适用场景** | 批量处理、自动化测试、只关心最终结果 |

```mermaid
sequenceDiagram
    participant U as 调用方
    participant G as agent.invoke()
    participant N as 节点们
    U->>G: invoke(input)
    G->>N: START → llm_call → tool_node → ... → END
    N-->>G: 最终 state dict
    G-->>U: {'messages': [...], 'llm_calls': 2}
```

> 📖 官方出处：[How-to: Call compiled graphs — invoke](https://langchain-ai.github.io/langgraph/how-tos/invoke/)

---

## 2. `agent.stream(input, stream_mode=...)` — 实时事件流

```python
for chunk in agent.stream(input_state, stream_mode="updates"):
    print(chunk)  # 每步执行后立即产出
```

**返回类型**：`Iterator`，逐个产出事件。事件结构由 `stream_mode` 决定。

> 📖 官方出处：[How-to: Stream graph state](https://langchain-ai.github.io/langgraph/how-tos/stream/)

---

### 2.1 `stream_mode="values"`（默认）— 完整状态快照

每步执行后输出**整个 State** 的当前值。

```python
for chunk in agent.stream(input_state, stream_mode="values"):
    print(chunk)

# 输出示例（逐步累积）：
# {'messages': [HumanMessage, AIMessage],          'llm_calls': 1}
# {'messages': [HumanMessage, AIMessage, ToolMsg],  'llm_calls': 1}
# {'messages': [HumanMessage, AIMessage, ToolMsg, AIMessage], 'llm_calls': 2}
```

| chunk 类型 | 含义 |
|------------|------|
| `dict` | 与 State schema 结构一致，每步多出一些内容 |

**适用场景**：需要每步拿到完整上下文（如调试、记录完整状态历史）。

---

### 2.2 `stream_mode="updates"` — 节点增量

每步执行后只输出**该节点返回的增量更新**。

```python
for chunk in agent.stream(input_state, stream_mode="updates"):
    print(chunk)

# 输出示例：
# {'llm_call':  {'messages': [AIMessage("我来算...")], 'llm_calls': 1}}
# {'tool_node': {'messages': [ToolMessage("7")]}}
# {'llm_call':  {'messages': [AIMessage("3+4=7")],  'llm_calls': 2}}
```

| chunk 类型 | 含义 |
|------------|------|
| `dict[str, dict]` | `{节点名: 该节点返回的字段}` |

**适用场景**：流式 UI 中显示"正在执行哪个节点"、只关心变化的部分。

---

### 2.3 `stream_mode="messages"` — Token 级消息流

产出 LLM 消息的 **token 级别流**，支持逐字打印。

```python
for chunk, metadata in agent.stream(input_state, stream_mode="messages"):
    if isinstance(chunk, AIMessage) and chunk.content:
        print(chunk.content, end="", flush=True)  # 逐 token 打印
```

| chunk 类型 | 含义 |
|------------|------|
| `tuple[BaseMessage, dict]` | `(消息块, 元数据)`，AIMessageChunk 逐 token 产出 |

**注意**：节点中即使用 `llm.invoke()`（非流式写法），在 `stream_mode="messages"` 上下文中 LangChain 也会**自动切换为流式**（Auto-Streaming 机制），无需修改节点代码。

**适用场景**：聊天界面逐字输出、用户体验敏感的实时交互。

---

### 2.4 `stream_mode="custom"` — 自定义数据

节点通过 `get_stream_writer()` 主动写入任意数据。

```python
from langgraph.config import get_stream_writer

def my_node(state):
    writer = get_stream_writer()
    writer({"progress": "50%", "step": "fetching_data"})
    return {"data": fetched}

# 消费端
for chunk in agent.stream(input, stream_mode="custom"):
    print(chunk)  # {"progress": "50%", "step": "fetching_data"}
```

**适用场景**：进度条、日志推送、自定义事件通知。

---

### 2.5 `stream_mode="debug"` — 调试信息

```python
for chunk in agent.stream(input, stream_mode="debug"):
    print(chunk)  # 详细的内部执行日志
```

**适用场景**：排查问题、理解图执行细节。

---

## stream_mode 总览

| stream_mode | chunk 结构 | 粒度 | 典型用途 |
|-------------|-----------|------|---------|
| `"values"` (默认) | `dict` — 完整状态 | 每步 | 调试、记录全量历史 |
| `"updates"` | `dict[str, dict]` — 节点增量 | 每步 | 流式 UI 状态提示 |
| `"messages"` | `tuple[BaseMessage, dict]` | **Token 级** | 聊天逐字输出 |
| `"custom"` | 自定义 | 任意 | 进度条、通知 |
| `"debug"` | `dict` — 调试信息 | 每步 | 排查 bug |

---

## invoke vs stream 对比

| | `invoke` | `stream` |
|---|---|---|
| **返回值** | `dict`（一次性） | `Iterator`（逐步） |
| **执行** | 阻塞到结束 | 每步实时产出 |
| **支持 stream_mode** | ❌ | ✅ |
| **最佳场景** | 批量处理、测试 | 实时 UI、流式展示 |

---

## 完整调用签名

```python
from dataclasses import dataclass

@dataclass
class UserContext:
    user_id: str

# invoke 完整签名
result = agent.invoke(
    input={"messages": [HumanMessage("你好")], "llm_calls": 0},
    config={"configurable": {"thread_id": "session-1"}},
    context=UserContext(user_id="user-001"),
)

# stream 完整签名
for chunk in agent.stream(
    input={"messages": [HumanMessage("你好")], "llm_calls": 0},
    config={"configurable": {"thread_id": "session-1"}},
    context=UserContext(user_id="user-001"),
    stream_mode="values",           # 或 "updates" / "messages" / "custom" / "debug"
):
    print(chunk)
```

---

## 官方参考

| 主题 | 链接 |
|------|------|
| invoke 用法 | https://langchain-ai.github.io/langgraph/how-tos/invoke/ |
| stream 用法 | https://langchain-ai.github.io/langgraph/how-tos/stream/ |
| 节点基础概念 | https://langchain-ai.github.io/langgraph/concepts/low_level/ |
| Graph API 参考 | https://langchain-ai.github.io/langgraph/reference/graphs/ |
