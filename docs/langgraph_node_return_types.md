# LangGraph 节点返回类型完全指南

> 如何让你的节点函数返回正确的值？本文清晰列出 **4 种返回类型**及其适用场景。

---

## 快速对照

```python
# ① dict — 只更新状态，路由由图边决定（最常用 ✅）
def my_node(state): return {"key": value}

# ② Command — 同时更新状态 + 动态指定下一节点
def my_node(state): return Command(update={...}, goto="next_node")

# ③ Send 列表 — 扇出到多个并行实例
def my_node(state): return [Send("node", arg) for arg in args]

# ④ None — 纯副作用，不改状态不控路由
def my_node(state): return None
```

---

## 1. `dict` — 更新状态（最基础 ⭐）

```python
def llm_call(state: MessagesState) -> dict:
    return {
        "messages": [response],
        "llm_calls": 1
    }
```

| 做了什么 | 不做什么 |
|----------|----------|
| ✅ 按 Reducer 规则合并到总状态 | ❌ 不管路由（由图的静态边决定） |
| ✅ 可以只返回部分字段 | ❌ 不能改变下一步去哪 |

**适用场景**：固定工作流，节点间路由在图定义时已经确定。

> 📖 官方出处：[Low-Level Concepts — Nodes](https://langchain-ai.github.io/langgraph/concepts/low_level/#nodes)

---

## 2. `Command` — 动态路由 + 状态更新 🔀

```python
from langgraph.types import Command

def execute_tool(state: State) -> Command[Literal["agent", "execute_tool"]]:
    try:
        result = run_tool(state['tool_call'])
        return Command(update={"tool_result": result}, goto="agent")
    except ToolError as e:
        # 让 LLM 看到错误并重试
        return Command(
            update={"tool_result": f"Tool error: {str(e)}"},
            goto="agent"
        )
```

| 参数 | 说明 |
|------|------|
| `update=` | 按 Reducer 规则更新的字段（和 dict 返回一样） |
| `goto=` | 动态指定下一节点，**优先级高于静态边** |

`goto` 可以取：
- `"node_name"` — 跳转到指定节点
- `"__end__"` — 终止图执行
- `[Send(...), Send(...)]` — 扇出到多个并行实例

**用 Command 改写你的 agent（去掉 `should_continue`）**：

```python
def llm_call(state: MessagesState) -> Command[Literal["tool_node", "__end__"]]:
    response = model_with_tools.invoke([SystemMessage(...)] + state["messages"])
    if response.tool_calls:
        return Command(update={"messages": [response]}, goto="tool_node")
    return Command(update={"messages": [response]}, goto="__end__")
```

路由逻辑内聚在节点内部，不再需要条件边函数。

**适用场景**：需要在节点内部根据结果动态决定去向。

> 📖 官方出处：[How-to: Create and control loops with Command](https://langchain-ai.github.io/langgraph/how-tos/command/)

---

## 3. `Send` 列表 — Map-Reduce 并行分发 ⚡

```python
from langgraph.types import Send

def continue_to_jokes(state: State):
    return [Send("tell_joke", {"topic": t}) for t in state["topics"]]
```

- 将一个节点**扇出**到多个并行实例，每个实例处理不同的输入
- 派生出来的节点执行完毕后，结果由下游节点汇总

**适用场景**：对列表中的每一项并行执行同一任务（如批量翻译、多文档摘要等）。

> 📖 官方出处：[How-to: Create map-reduce branches with Send](https://langchain-ai.github.io/langgraph/how-tos/send/)

---

## 4. `None` — 纯副作用节点 📝

```python
def log_state(state: MessagesState) -> None:
    print(f"当前消息数: {len(state['messages'])}")
    return None  # 可省略
```

- 只执行副作用（日志、通知、发送邮件等）
- 不修改任何状态，不控制路由

**适用场景**：监控、日志、告警等非业务逻辑节点。

---

## 四种类型对比总表

| 返回类型 | 更新状态 | 控制路由 | 并行分发 | 典型场景 |
|----------|:---:|:---:|:---:|------|
| `dict` | ✅ | ❌ | ❌ | 固定工作流 |
| `Command` | ✅ | ✅ | ❌ | 动态路由 |
| `Send` 列表 | ❌ | ➖ 扇出 | ✅ | 并行处理 |
| `None` | ❌ | ❌ | ❌ | 副作用 |

---

## 官方参考

| 主题 | 链接 |
|------|------|
| 节点基础概念 | https://langchain-ai.github.io/langgraph/concepts/low_level/ |
| Command 完整用法 | https://langchain-ai.github.io/langgraph/how-tos/command/ |
| Send 并行分发 | https://langchain-ai.github.io/langgraph/how-tos/send/ |
| 类型 API 参考 | https://langchain-ai.github.io/langgraph/reference/types/ |
