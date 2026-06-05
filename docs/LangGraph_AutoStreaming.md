# LangGraph Auto-Streaming 机制揭秘

> 当 `llm.invoke()` 遇上 `graph.stream(stream_mode="messages")`，一场"瞒天过海"的流式传输悄然发生。

---

## 一、直觉误区

看下面这段代码，你的第一反应是什么？

```python
def chat_node(state: MessagesState) -> MessagesState:
    messages = state["messages"]
    response = llm.invoke(messages)   # ← 这不是非流式调用吗？
    return {"messages": [response]}


for chunk, metadata in graph.stream(
    {"messages": [HumanMessage(content=user_input)]},
    thread_config,
    stream_mode="messages",
):
    if isinstance(chunk, AIMessage) and chunk.content:
        print(chunk.content, end="", flush=True)
```

**直觉**：`llm.invoke()` 是非流式的，等完整响应返回后，`graph.stream(stream_mode="messages")` 再把完整消息拆成 token 逐段打印——"伪流式"。

**真相**：❌ 完全相反！这是**端到端的真正流式**。

---

## 二、Auto-Streaming：LangChain 的"魔法"

LangChain 文档中明确记载了 **Auto-streaming chat models** 机制：

> When you `invoke()` a chat model, LangChain will **automatically switch to an internal streaming mode** if it detects that you are trying to stream the overall application.
>
> — LangChain Docs

### 工作原理

```
┌─────────────────────────────────────────────────────────┐
│  graph.stream(stream_mode="messages")                   │
│    │                                                     │
│    │ ① 检测到 stream_mode="messages"                     │
│    │                                                     │
│    ▼                                                     │
│  chat_node 中 llm.invoke(messages)                       │
│    │                                                     │
│    │ ② LangChain 自动拦截 invoke                         │
│    │    发现上层在流式模式中                              │
│    │                                                     │
│    ▼                                                     │
│  内部切换到 stream() 模式                                │
│    │                                                     │
│    │ ③ 向 DeepSeek 发送流式 HTTP 请求 (SSE)              │
│    │                                                     │
│    ▼                                                     │
│  逐 token 到达 → 触发 on_llm_new_token 回调              │
│    │                                                     │
│    │ ④ LangGraph 包装成 AIMessageChunk 逐块 yield        │
│    │                                                     │
│    ▼                                                     │
│  for 循环逐块打印 ← 真正的流式输出 🎉                    │
└─────────────────────────────────────────────────────────┘
```

### 关键点

| 层面 | 表现 | 实质 |
|------|------|------|
| **代码写法** | `llm.invoke(messages)` | 看起来是非流式 API |
| **HTTP 传输** | SSE (Server-Sent Events) | **真正的流式** ✅ |
| **终端效果** | 逐字打印 | 真正的逐 token 输出 ✅ |

`llm.invoke()` 只是一个"障眼法"——在 LangGraph 流式上下文中，它被自动替换为流式调用，对开发者完全透明。

---

## 三、为什么设计成这样？

### 3.1 对开发者友好

```python
# 节点函数可以统一用 invoke 写法，无需区分流式/非流式
def chat_node(state: MessagesState) -> MessagesState:
    messages = state["messages"]
    response = llm.invoke(messages)   # 同一行代码，两种行为
    return {"messages": [response]}


# 上层决定是否流式
graph.stream(inputs, stream_mode="messages")   # → 自动流式
graph.invoke(inputs)                            # → 非流式
```

### 3.2 节点职责单一

节点只需要关心"调用 LLM 获取回复"，不需要知道上层是流式还是非流式。LangGraph 框架负责在运行时根据 `stream_mode` 自动适配。

### 3.3 兼容性好

同一个图可以既支持 `graph.invoke()`（非流式），也支持 `graph.stream(stream_mode="messages")`（流式），节点代码完全不用改。

---

## 四、验证方法

想知道 HTTP 层面到底是不是真的流式？可以用 `httpx` 抓包验证：

```python
import httpx

# 在 ChatOpenAI 的 http_client 上挂载事件钩子
def log_response(chunks):
    def on_chunk(chunk):
        chunks.append(chunk)
        print(f"[CHUNK] {len(chunk)} bytes")
    return on_chunk

# 或者直接用 Wireshark / Charles 抓包观察
# 流式请求的 Response Headers 中会有：
#   transfer-encoding: chunked
#   content-type: text/event-stream
```

或者在 `ChatOpenAI` 初始化时显式设置 `streaming=True`，效果完全一样：

```python
llm = ChatOpenAI(
    ...,
    # streaming=True,   ← 显式设置和不设置效果相同（auto-streaming 会自动开启）
)
```

---

## 五、小结

| 问题 | 答案 |
|------|------|
| `llm.invoke()` 在流式模式下是伪流式吗？ | **不是**，是真正的流式 |
| HTTP 传输是流式吗？ | **是**，SSE 逐 token 传输 |
| 谁负责自动切换？ | LangChain 的 Auto-streaming 机制 |
| 对开发者透明吗？ | **完全透明**，无需改代码 |

### 一句话总结

> **在 LangGraph 的 `stream_mode="messages"` 下，`llm.invoke()` 是一个"披着 invoke 外衣的 stream"——代码写的是 invoke，底层跑的是流式，开发者零感知。**

---

*文档基于 LangChain + LangGraph 官方文档及 demo2.py 实际代码分析生成。*
