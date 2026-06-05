# LangGraph context_schema 机制详解

> 基于 `demo3.py` — 多用户客服机器人演示

---

## 一、什么是 context_schema

`StateGraph` 和 `create_agent` 都接受 `context_schema` 参数，用于定义**不可变的临时上下文**，与可变的持久化 **State** 分离：

| 维度 | State | Context |
|------|-------|---------|
| **可变性** | ✅ 节点可写入 | ❌ 只读 |
| **持久化** | ✅ checkpointer 存储 | ❌ 每次调用传入 |
| **节点访问** | 函数参数 `state["key"]` | `runtime: Runtime[Context]` |
| **Reducer** | 可定义 reducer | 无 reducer |
| **典型用途** | 对话历史、中间结果 | 用户 ID、会员等级、DB 连接、feature flags |

---

## 二、声明方式

### 2.1 在 StateGraph 中

```python
from dataclasses import dataclass
from langgraph.graph import StateGraph, MessagesState

@dataclass
class UserContext:
    user_id: str
    user_name: str
    membership_level: str  # "vip" | "regular" | "new"

builder = StateGraph(
    state_schema=MessagesState,    # 可变 State
    context_schema=UserContext,    # 不可变 Context
)
```

Context schema 支持 3 种类型：
- `@dataclass` （推荐，类型安全 + IDE 补全）
- `pydantic.BaseModel`
- `TypedDict`

### 2.2 在 create_agent 中

```python
from langchain.agents import create_agent

agent = create_agent(
    model="openai:gpt-4",
    tools=[...],
    context_schema=UserContext,
)
```

---

## 三、节点中访问 Context

节点函数**第 2 个参数**声明为 `runtime: Runtime[ContextT]`，LangGraph 会自动注入：

```python
from langgraph.runtime import Runtime

def chat_node(state: MessagesState, runtime: Runtime[UserContext]) -> MessagesState:
    ctx = runtime.context                # 类型安全的访问
    level = ctx.membership_level         # IDE 自动补全

    if level == "vip":
        tone = "恭敬热情"
    elif level == "regular":
        tone = "友好专业"
    else:
        tone = "欢迎引导"

    # 根据 ctx 构造不同的 system prompt
    ...
```

**关键**：`Runtime` 的泛型参数 `[UserContext]` 由 `StateGraph` 的 `context_schema` 自动推导，无需手动指定。

---

## 四、调用时传入 Context

### 4.1 invoke()

```python
graph.invoke(
    {"messages": [HumanMessage(content="你好")]},
    config={"configurable": {"thread_id": "user-001"}},
    context=UserContext(              # ← 通过 context= 参数传入
        user_id="u_001",
        user_name="Alice",
        membership_level="vip",
    ),
)
```

### 4.2 stream()

```python
for chunk in graph.stream(
    {"messages": [HumanMessage(content="你好")]},
    config={"configurable": {"thread_id": "user-001"}},
    context=UserContext(user_id="u_001", user_name="Alice", membership_level="vip"),
    stream_mode="messages",
):
    ...
```

### 4.3 dict 自动转换

如果 context_schema 是 dataclass 或 Pydantic，可以直接传 dict：

```python
graph.invoke(
    ...,
    context={"user_id": "u_001", "user_name": "Alice", "membership_level": "vip"},
)
```

框架会自动调用 `UserContext(**dict)` 完成实例化。

---

## 五、Context 与 State 的生命周期对比

```mermaid
sequenceDiagram
    participant Caller
    participant Graph
    participant State
    participant Context

    Note over Caller,Context: ═══ 第一轮调用 ═══

    Caller->>Graph: stream(input, context={user: Alice})
    Graph->>Context: 保存到 Runtime(context=Alice)
    Graph->>Graph: 执行节点，runtime.context 可读
    Graph->>State: 节点写入 → State 更新 & 持久化
    Graph-->>Caller: yield chunks

    Note over Caller,Context: ═══ 第二轮调用（同 thread_id）═══

    Caller->>Graph: stream(input, context={user: Alice})
    Graph->>State: 从 checkpoint 恢复
    Graph->>Context: 新建 Runtime(context=Alice) ← 每次都重新传入！
    Graph->>Graph: 执行节点
    Graph->>State: 追加新消息 → 持久化
    Graph-->>Caller: yield chunks

    Note over Caller,Context: ═══ 第三轮调用（切换用户）═══

    Caller->>Graph: stream(input, context={user: Bob}, new_thread_id)
    Graph->>State: 新 thread → 空白 State
    Graph->>Context: Runtime(context=Bob)
    Graph->>Graph: 执行节点（不同风格！）
    Graph-->>Caller: yield chunks
```

**关键结论**：
- Context **不持久化**：每次 `invoke/stream` 都需要重新传入
- State **自动持久化**：同 `thread_id` 下对话历史自动保留
- 切换用户 = 换 context + 换 thread_id，实现身份隔离

---

## 六、常见场景

| 场景 | Context 内容 | 作用 |
|------|-------------|------|
| 多租户 SaaS | `tenant_id`, `plan` | 不同租户的数据隔离 & 功能差异 |
| 用户个性化 | `user_id`, `prefs` | 回复风格、语言偏好 |
| A/B 测试 | `experiment_group` | 控制同一回复的不同变体 |
| 权限控制 | `role`, `permissions` | 控制 tools 可见性 |
| 环境配置 | `db_connection`, `api_client` | 注入外部资源（不可序列化对象） |

---

## 七、注意事项

1. **Context 不可变**：节点只能读取，不能修改。需要可变的跨节点数据请用 State。
2. **不要放大量数据**：Context 每次调用都重新传入，大数据放 Store 或外部 DB。
3. **与 config 的区别**：`config.configurable` 适合 thread_id 等基础设施参数；`context` 适合业务层面的元数据。
4. **v0.6 变更**：旧版的 `config_schema` 已废弃，统一使用 `context_schema`。
