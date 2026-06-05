# MessagesState 更新时机详解

> 基于 `demo2.py` 的完整分析

---

## 什么是 MessagesState

```python
class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
```

核心在于 `Annotated[..., add_messages]`——它告诉 LangGraph：该字段的更新方式是 **追加（append）**，而非覆盖。

---

## State 更新的 4 个时机

### 时机 ①：手动注入 —— `graph.update_state()`

**触发位置**：`main()` 第 108 行  
**触发次数**：程序启动后仅一次  

```python
graph.update_state(config=thread_config, values={"messages": [SYSTEM_PROMPT]})
```

**行为**：

- 向空的 state 写入一条 `SystemMessage`
- 不经过任何 graph 节点，由 `InMemorySaver` 直接保存为 checkpoint

```
操作前: state = {}
操作后: state = {messages: [SystemMessage("你是一个友好的AI助手...")]}
```

---

### 时机 ②：输入传播 —— `graph.stream()` 上游边处理

**触发位置**：`get_response()` 第 84 行  
**触发次数**：每轮用户输入一次  

```python
graph.stream(
    {"messages": [HumanMessage(content=user_input)]},
    thread_config,
    stream_mode="messages",
)
```

当 `stream()` 被调用时，LangGraph 内部分为两个步骤：

#### Step A：上游边处理输入

框架将 `{"messages": [HumanMessage]}` 作为输入，经过 `START → chat` 这条边。此时 `add_messages` reducer 生效，将 HumanMessage **追加**到现有 `messages` 列表中：

```
调用前 state:   [SystemMessage]
调用时输入:     {"messages": [HumanMessage("你好")]}
          ↓  add_messages reducer
节点看到:       [SystemMessage, HumanMessage("你好")]
```

#### Step B：节点执行并写回

`chat_node` 返回 `{"messages": [AIMessage]}`，同样走 `add_messages` 追加：

```
chat_node 返回: {"messages": [AIMessage("你好！很高兴认识你！")]}
          ↓  add_messages reducer
最终 state:    [SystemMessage, HumanMessage("你好"), AIMessage("你好！很高兴认识你！")]
```

---

### 时机 ③：节点输出写入 —— `chat_node` 返回

**触发位置**：`chat_node()` 第 52 行  
**触发次数**：每轮对话一次  

```python
def chat_node(state: MessagesState) -> MessagesState:
    messages = state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}  # ← 这里触发更新
```

节点函数返回的字典会被 `add_messages` reducer 处理，将 AI 回复追加到 `messages` 末尾。

---

### 时机 ④：自动保存 checkpoint —— `stream()` 结束时

**触发时机**：每轮 `stream()` 执行完毕  

LangGraph 自动将最终 state 保存为 checkpoint（通过 `InMemorySaver`）。下一轮 `stream()` 会从此 checkpoint 恢复，保证对话连贯性。

---

## 完整时序图

```mermaid
sequenceDiagram
    participant Main
    participant Graph
    participant State
    participant LLM

    Note over Main,LLM: ═══ 初始化 ═══
    Main->>Graph: update_state({messages: [SystemPrompt]})
    Graph->>State: 追加 → [SystemPrompt]
    Graph->>Graph: 保存 checkpoint #0

    Note over Main,LLM: ═══ 第 1 轮对话 ═══
    Main->>Graph: stream({messages: [HumanMsg("你好")]})
    Graph->>State: add_messages → [SystemPrompt, HumanMsg("你好")]
    Graph->>LLM: chat_node 调用 llm.invoke()
    LLM-->>Graph: AIMessage("你好！")
    Graph->>State: add_messages → [SystemPrompt, HumanMsg, AIMessage]
    Graph->>Graph: 保存 checkpoint #1

    Note over Main,LLM: ═══ 第 2 轮对话 ═══
    Main->>Graph: stream({messages: [HumanMsg("我叫什么")]})
    Graph->>State: 从 checkpoint #1 恢复
    Graph->>State: add_messages → [..., HumanMsg("我叫什么")]
    Graph->>LLM: chat_node 看到全部历史 + 新问题
    LLM-->>Graph: AIMessage("你叫小明")
    Graph->>State: add_messages → [..., AIMessage("你叫小明")]
    Graph->>Graph: 保存 checkpoint #2
```

---

## 总结对比

| 操作 | State 变化 | Reducer 行为 |
|------|-----------|-------------|
| `update_state()` | `[SystemPrompt]` | 无 reducer，直接设置初始值 |
| `stream()` 输入 | `[..., HumanMessage]` | `add_messages` 追加新的 HumanMessage |
| `chat_node` 返回 | `[..., AIMessage]` | `add_messages` 追加 AI 回复 |
| `stream()` 结束 | 不变 | 自动保存 checkpoint |

---

## 核心结论

`MessagesState` 在整个程序运行期间是 **只增不减** 的：

1. `add_messages` reducer 确保每次更新都是追加，不会覆盖历史
2. `InMemorySaver` 的 checkpoint 机制确保每次 `stream()` 都能从上一轮的完整 state 恢复
3. 这两个机制共同实现了连续对话的上下文记忆
