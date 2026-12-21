# FastMCP 与 MCP Python SDK 协议栈源码精读

> **适用岗位**：Track C AI Agent 全栈 / 后端平台（核心必修），兼顾 Track B Infra（大模型网关与高并发推理协同）与 Track A 算法工程师（Tool Use / Function Calling 协议与上下文预算优化）。  
> **源码核验版本口径**：基于 `modelcontextprotocol/python-sdk` v1.x 生产主流架构（v1.9–v1.26+，核心覆盖 `src/mcp/shared/session.py`、`src/mcp/server/session.py`、`src/mcp/server/lowlevel/server.py`、`src/mcp/server/streamable_http.py`、`src/mcp/server/streamable_http_manager.py`、`src/mcp/server/transport_security.py`、`src/mcp/server/fastmcp/` 与 `src/mcp/server/auth/`）以及独立演进的 `jlowin/fastmcp`（现已迁移托管于 `PrefectHQ/fastmcp`）FastMCP 2.x 源码（覆盖 `ToolManager`/`ResourceManager`/`PromptManager`、`FunctionTool`/`ParsedFunction`、`Context`、`Middleware`、`OAuthProxy`/`JWTVerifier` 与 `FastMCPProxy`），并同步标注 MCP 协议 `2025-03-26` → `2025-06-18`/`2025-11-25` → 2026 无状态 Streamable HTTP 演进与 Python SDK v2.x（`MCPServer` / `JSONRPCDispatcher`）/ FastMCP 3.x 鉴权解耦边界。  
> **核心定位**：把 AI Agent 时代事实标准的工具与上下文协议栈 MCP（Model Context Protocol）从“装饰器 Demo 认知”彻底解剖到字节流、ASGI 状态机、AnyIO 内存队列多路复用、Pydantic 动态反射、ContextVar 依赖注入、OAuth 2.1 零信任鉴权与企业级沙箱防线的源码级工程掌控。  
> **与既有 598 篇知识库的衔接点**：向上承接知识库中关于 Agent ReAct/Plan-and-Execute 循环、Function Calling Schema 约束解码（参见 `SRC_02` SGLang 约束解码与结构化输出）以及 Multi-Agent 编排框架的工具接入层；向下衔接 `SRC_01` vLLM V1 Prefix Caching 与 KV Cache 显存账本（量化分析 MCP Tool Schema 注入对 LLM Prefill TTFT 与缓存命中率的直接影响），打通“大模型推理层 ↔ 协议传输层 ↔ 企业工具执行层”全链路。

---

## 一、适用岗位定位与 30 秒架构电梯回答

### 1.1 三轨岗位差异化考察侧重点

2025–2026 年字节、阿里、腾讯等一线大厂在 AI Agent 平台与基础设施面试中，对 MCP 协议栈的考察已经彻底越过“会写 `@mcp.tool()` 装饰器”的入门阶段，而是沿着 **协议语义 → 传输多路复用 → 并发隔离 → 安全边界** 四条主线向下穿透：

| 岗位轨道 | 核心面试聚焦点 | 必须穿透的源码模块 | 区分 P7 与 P8/Staff 的分水岭 |
| :--- | :--- | :--- | :--- |
| **Track C（AI Agent 全栈 / 后端平台 · 核心）** | JSON-RPC 2.0 双向生命周期、Streamable HTTP 单端点双向复用、`Mcp-Session-Id` 路由与 `Last-Event-ID` 断线重放、Python 签名到 JSON Schema 反射、`Context` 注入与 `Middleware` 洋葱链、OAuth 2.1 与企业多租户工具沙箱 | `src/mcp/server/session.py`、`lowlevel/server.py`、`streamable_http.py`、`streamable_http_manager.py`、`fastmcp/utilities/func_metadata.py`、`fastmcp/server/middleware/`、`fastmcp/server/auth/` | 能否讲透 `StreamableHTTPServerTransport` 用 `_request_streams` + `GET_STREAM_KEY` 实现单端点全双工复用的细节；能否设计无粘性会话的水平扩容方案与防 Confused Deputy 的零信任网关 |
| **Track B（Infra / 大模型网关 / 高并发系统）** | 长连接 SSE 内存与 FD 账本、Uvicorn 多 Worker 状态一致性、AnyIO 事件循环防阻塞、Tool Schema 膨胀对推理集群 Prefix Cache 命中率与 TTFT 的传导效应、高并发背压与流控 | `streamable_http_manager.py`、`shared/session.py`、`transport_security.py`、`fastmcp/utilities/json_schema.py` | 能否手算万级并发 Agent SSE 会话的常驻内存与 `EventStore` 环形缓冲上限，并把 MCP `tools/list` 动态抖动与 vLLM APC 缓存雪崩建立因果闭环 |
| **Track A（模型算法 / Agent Post-Training）** | Tool Schema 描述压缩与 Token 税优化、`pre_parse_json` 对小模型脏 JSON 参数的容错机制、Structured Output (`outputSchema`) 与 Sampling (`sampling/createMessage`) 反向回调对 RL 轨迹采集的影响 | `fastmcp/utilities/func_metadata.py`、`fastmcp/tools/tool.py`、`server/session.py` (`create_message`) | 能否从 `ArgModelBase` + `compress_schema` 反推 Tool Calling SFT/RL 数据格式规范，避免 `$defs` 深层嵌套和参数类型漂移导致的工具调用失败率飙升 |

### 1.2 30 秒 Staff / P8+ 级架构电梯回答

> “MCP Python 生态的真实架构是一套**四层解耦的异步全双工 JSON-RPC 2.0 协议栈**，而官方 `modelcontextprotocol/python-sdk` 与独立演进的 `PrefectHQ/fastmcp`（原 `jlowin/fastmcp`）分别承担了**协议内核**与**企业级开发框架**的角色。最底层是传输层，2025 年起的 **Streamable HTTP** 彻底取代了旧版双端点 HTTP+SSE：它在单一 `/mcp` 端点上，由 `StreamableHTTPSessionManager` 按 `Mcp-Session-Id` 路由状态（或开启 `stateless_http=True` 彻底无状态化），内部由 `StreamableHTTPServerTransport` 借助 `anyio` 内存通道字典 `_request_streams` 与哨兵键 `GET_STREAM_KEY` 实现 POST 响应、服务端反向请求（Sampling/Elicitation）与独立 GET SSE 推送的严格隔离，并通过 `EventStore` + `Last-Event-ID` 支撑断线重放。第二层是 `BaseSession` 与 `ServerSession` 构成的异步全双工引擎与 `InitializationState` 握手状态机，保证 `initialize → notifications/initialized` 之前拒绝一切业务 RPC，并允许工具执行中途反向发起 `sampling/createMessage` 而不死锁。第三层是 `lowlevel.Server` 通过 `ContextVar`（`request_ctx`）将单次请求会话与进度令牌无侵入透传到协程上下文。最上层是 FastMCP 的元编程层，借助 `func_metadata` 与 Pydantic `create_model` 把 Python 类型注解和 `Annotated` 自动反射为 JSON Schema，剔除 `Context` 参数并注入运行时句柄，同时在 FastMCP 2.x 中补齐了洋葱式 `Middleware`、`OAuthProxy` 桥接非 DCR 身份提供商（RFC 9728 / RFC 8707）与 `mount`/`FastMCPProxy` 联邦编排。在生产落地时，核心工程战役集中在三点：多副本无状态/粘性路由一致性、事件循环零阻塞与内存防泄漏、以及防止 Token Passthrough 与 Tool Poisoning 的企业级安全沙箱。”

### 1.3 官方 `mcp.server.fastmcp` vs 独立 `PrefectHQ/fastmcp` 2.x/3.x 血缘与架构分化

大厂面试极爱追问“你用的是官方 SDK 里自带的 `FastMCP` 还是独立仓库的 `fastmcp`？两者源码差异在哪？”理清二者真实演进谱系是避免答偏的前提：

| 对比维度 | 官方 SDK 内置 `mcp.server.fastmcp`（v1.x） | 官方 SDK v2.x 演进（`MCPServer`） | 独立 `PrefectHQ/fastmcp` 2.x（原 `jlowin/fastmcp`） | 生产架构选型结论 |
| :--- | :--- | :--- | :--- | :--- |
| **代码血缘** | 由 Jeremiah Lowin 将 FastMCP 1.0 捐献合入 `modelcontextprotocol/python-sdk` | 官方将内置 `FastMCP` 重命名为 `MCPServer`，底层用 `JSONRPCDispatcher`/`ServerRunner` 重构 `BaseSession` | FastMCP 原作者持续迭代的独立框架，底层复用官方 `mcp.server.lowlevel.Server` 与协议类型，上层全面企业化重构 | 轻量单服务/严控依赖选官方 SDK；企业级网关、组合编排、复杂鉴权选独立 FastMCP 2.x+ |
| **核心管理层** | `ToolManager` / `ResourceManager` / `PromptManager` + `utilities/func_metadata.py` | 精简并拆分校验与执行（`validate_arguments` + `call_fn`） | `FunctionTool` / `ParsedFunction` 增强，支持 `output_schema`、`mask_error_details`、工具转换与动态启停 | 独立 FastMCP 2.x 对 Schema 压缩与错误脱敏支持更完善 |
| **请求拦截管线** | 仅支持 ASGI/Starlette HTTP 级中间件，缺乏 MCP 协议语义级中间件 | 提供低层路由拦截，但无开箱即用协议级中间件栈 | 原生 **MCP 协议级洋葱 `Middleware`**（`on_message`、`on_call_tool`、`on_list_tools` 等），覆盖 stdio 与 HTTP 全传输 | 审计日志、租户配额、限流、工具级权限控制强依赖协议级 Middleware |
| **组合与联邦** | 不支持多 Server 组合挂载 | 基础路由组合 | `mount()`（动态委派）、`import_server()`（2.x 静态拷贝，后续 3.x/4.x 统一收敛到 `mount(namespace=...)`）与 `FastMCPProxy` | 多团队微服务聚合为统一企业 MCP Gateway 的关键能力 |
| **OAuth 2.1 生态** | 提供基础 `OAuthAuthorizationServerProvider`、`BearerAuthBackend`、`RequireAuthMiddleware` 与 RFC 9728 路由 | 强化 Resource Server 模式与 `TransportSecuritySettings` DNS Rebinding 防护 | 内置 `JWTVerifier`、`RemoteAuthProvider` 及 **`OAuthProxy`**（为不支持 DCR 的 GitHub/Google/企业 OIDC 提供透明 DCR 代理）；3.x 进一步将认证与组件级 `auth=` 授权解耦 | 企业内网接入飞书/钉钉/GitHub/Azure AD 时，`OAuthProxy` 是刚需 |

---

## 二、真实仓库代码拓扑与端到端架构图

### 2.1 双仓真实目录拓扑对照（精准到核心文件）

以下目录树严格核验自 `modelcontextprotocol/python-sdk` 与 `PrefectHQ/fastmcp`（`jlowin/fastmcp`）真实仓库结构，标注了 2025–2026 核心演进锚点：

```text
modelcontextprotocol/python-sdk/
└── src/mcp/
    ├── types.py                                    # 全量 MCP 协议 Pydantic Schema（JSONRPCMessage / Capabilities / Tool / Elicit / Sampling）
    ├── shared/
    │   ├── session.py                              # BaseSession / RequestResponder / _receive_loop / send_request（v2 重构为 JSONRPCDispatcher）
    │   ├── message.py                              # SessionMessage / ServerMessageMetadata / ClientMessageMetadata
    │   ├── context.py                              # RequestContext（跨层透传 request_id / meta / session / lifespan_context）
    │   ├── exceptions.py                           # McpError（包装 ErrorData code/message/data）
    │   └── version.py                              # SUPPORTED_PROTOCOL_VERSIONS 协议版本协商集合
    ├── server/
    │   ├── session.py                              # ServerSession / InitializationState（握手状态机 + 服务端反向请求 create_message/elicit）
    │   ├── lowlevel/
    │   │   ├── server.py                           # Server / request_ctx ContextVar / 装饰器注册与 handler 分发
    │   │   └── helper_types.py                     # ReadResourceContents 等底层辅助结构
    │   ├── stdio.py                                # stdio_server（stdin/stdout 换行分隔 JSON-RPC 传输）
    │   ├── sse.py                                  # [Legacy 2024-11-05] SseServerTransport（双端点 /sse + /messages）
    │   ├── streamable_http.py                      # [主力] StreamableHTTPServerTransport / EventStore / GET_STREAM_KEY / _replay_events
    │   ├── streamable_http_manager.py              # [主力] StreamableHTTPSessionManager（有状态会话池 + 无状态模式 + 空闲回收）
    │   ├── transport_security.py                   # TransportSecuritySettings / TransportSecurityMiddleware（Host/Origin DNS Rebinding 防护）
    │   ├── auth/
    │   │   ├── provider.py                         # OAuthAuthorizationServerProvider / TokenVerifier / AccessToken
    │   │   ├── routes.py                           # RFC 8414 / RFC 9728 /.well-known 元数据端点与 OAuth 2.1 路由装配
    │   │   ├── handlers/                           # authorize.py / token.py / register.py / revoke.py
    │   │   └── middleware/
    │   │       ├── bearer_auth.py                  # BearerAuthBackend / RequireAuthMiddleware / AuthenticatedUser
    │   │       └── auth_context.py                 # AuthContextMiddleware / auth_context_var / get_access_token
    │   └── fastmcp/                                # 官方内置 FastMCP（SDK v2 重命名为 mcp/server/mcpserver/）
    │       ├── server.py                           # FastMCP / Context / streamable_http_app() / run()
    │       ├── tools/
    │       │   ├── base.py                         # Tool（基于 func_metadata 封装执行与结果归一化）
    │       │   └── tool_manager.py                 # ToolManager（工具注册表、去重、call_tool 调度）
    │       ├── resources/
    │       │   ├── base.py                         # Resource / FunctionResource
    │       │   ├── templates.py                    # ResourceTemplate（RFC 6570 简化 URI 模板正则匹配）
    │       │   └── resource_manager.py             # ResourceManager（静态 URI 与模板路由匹配）
    │       ├── prompts/
    │       │   ├── base.py                         # Prompt / Message
    │       │   └── manager.py                      # PromptManager
    │       └── utilities/
    │           ├── func_metadata.py                # func_metadata / FuncMetadata / ArgModelBase / pre_parse_json
    │           └── context_injection.py            # find_context_parameter / inject_context
    └── client/
        ├── session.py                              # ClientSession（客户端握手、call_tool、处理服务端 Sampling/Roots 回调）
        └── streamable_http.py                      # streamablehttp_client（v2 规范化为 streamable_http_client）

PrefectHQ/fastmcp/ (原 jlowin/fastmcp 2.x 主干)
└── src/fastmcp/
    ├── server/
    │   ├── server.py                               # FastMCP（企业级主入口：mount / import_server / as_proxy / add_middleware / http_app）
    │   ├── context.py                              # Context（sample / elicit / report_progress / info / read_resource / request_context）
    │   ├── dependencies.py                         # get_context / get_http_request / get_http_headers / get_access_token / Depends
    │   ├── http.py                                 # create_streamable_http_app / create_sse_app（Starlette 路由与中间件编排）
    │   ├── proxy.py                                # FastMCPProxy / ProxyTool / ProxyClient（透明反向代理远端 MCP）
    │   ├── middleware/
    │   │   ├── middleware.py                       # Middleware / MiddlewareContext（全协议生命周期洋葱切面）
    │   │   ├── logging.py                          # LoggingMiddleware / StructuredLoggingMiddleware
    │   │   ├── rate_limiting.py                    # RateLimitingMiddleware（令牌桶限流）
    │   │   └── error_handling.py                   # ErrorHandlingMiddleware（统一异常收敛与审计）
    │   └── auth/
    │       ├── auth.py                             # AuthProvider / TokenVerifier / OAuthProvider / RemoteAuthProvider
    │       ├── oauth_proxy.py                      # OAuthProxy（为无 DCR 的上游 IdP 桥接 MCP OAuth 2.1 DCR 协议）
    │       └── providers/
    │           ├── jwt.py                          # JWTVerifier（RS256/ES256 JWKS 验签、aud/iss/exp 校验）
    │           └── ...                             # GitHubProvider / GoogleProvider / WorkOS / AuthKit 等开箱适配
    ├── tools/
    │   ├── tool.py                                 # Tool / FunctionTool / ParsedFunction / ToolResult
    │   └── tool_manager.py                         # ToolManager（支持 mask_error_details、多 Server 挂载解析、Transform）
    ├── resources/
    │   └── resource_manager.py                     # ResourceManager（静态资源与模板匹配、挂载前缀改写）
    ├── prompts/
    │   └── prompt_manager.py                       # PromptManager
    └── utilities/
        ├── func_metadata.py                        # 签名反射与返回类型 Structured Output 解析
        └── json_schema.py                          # compress_schema（裁剪无用 $defs、压缩 LLM Token 占用）
```

### 2.2 端到端六层总体架构图

```mermaid
flowchart TD
    subgraph L1["Layer 1: 接入安全与鉴权边界 (ASGI / Starlette)"]
        Client["MCP Client / Agent Host (Streamable HTTP POST/GET/DELETE)"]
        DNSGuard["TransportSecurityMiddleware (Host/Origin DNS Rebinding 防护)"]
        AuthMW["BearerAuthBackend + RequireAuthMiddleware + AuthContextMiddleware"]
        WellKnown["RFC 9728 / RFC 8414 /.well-known 元数据 & OAuthProxy 路由"]
    end

    subgraph L2["Layer 2: Streamable HTTP 传输与多路复用层"]
        SessMgr["StreamableHTTPSessionManager (_server_instances 会话池 / stateless_http 模式)"]
        Transport["StreamableHTTPServerTransport (_request_streams 字典 + GET_STREAM_KEY)"]
        EvStore["EventStore 接口 (store_event / replay_events_after 断线重放)"]
    end

    subgraph L3["Layer 3: 全双工 JSON-RPC 2.0 会话状态机"]
        BaseSess["BaseSession (_receive_loop + _response_streams + send_request)"]
        SrvSess["ServerSession (InitializationState 状态机 + create_message / elicit / progress)"]
    end

    subgraph L4["Layer 4: Low-Level 协议路由与协程上下文"]
        LowSrv["lowlevel.Server (request_handlers / notification_handlers)"]
        ReqCtx["ContextVar: request_ctx + auth_context_var (零串台协程隔离)"]
    end

    subgraph L5["Layer 5: FastMCP 2.x 中间件、反射与注册中心"]
        MWChain["Middleware 洋葱链 (on_message -> on_request -> on_call_tool)"]
        Mgrs["ToolManager / ResourceManager / PromptManager"]
        Meta["FuncMetadata / ParsedFunction (签名反射 + pre_parse_json + Context 注入)"]
        Proxy["mount() 动态委派 / FastMCPProxy 远端联邦"]
    end

    subgraph L6["Layer 6: 企业级工具执行与零信任沙箱"]
        CtxObj["Context 运行时句柄 (report_progress / sample / info / get_access_token)"]
        Sandbox["隔离执行面 (MicroVM / gVisor / 细粒度 RBAC / 参数白名单与超时熔断)"]
    end

    Client --> DNSGuard
    DNSGuard --> AuthMW
    DNSGuard -.-> WellKnown
    AuthMW --> SessMgr
    SessMgr --> Transport
    Transport <--> EvStore
    Transport <--> BaseSess
    BaseSess --> SrvSess
    SrvSess --> LowSrv
    LowSrv --> ReqCtx
    LowSrv --> MWChain
    MWChain --> Mgrs
    MWChain -.-> Proxy
    Mgrs --> Meta
    Meta --> CtxObj
    ReqCtx -.-> CtxObj
    Meta --> Sandbox
    CtxObj -.-> SrvSess
```

### 2.3 Streamable HTTP 全双工交互、反向 Sampling 与 `Last-Event-ID` 断线重放时序图

下图严格呈现一个生产级有状态 Streamable HTTP 会话从握手、长耗时工具执行期间的双向嵌套通信（服务端经同一 POST SSE 通道下推 Progress 与反向 Sampling 请求，客户端经新 POST 回传 Sampling 响应）、中途断网后的 `Last-Event-ID` 断点续传，直至 `DELETE /mcp` 优雅回收的完整时序：

```mermaid
sequenceDiagram
    participant C as MCP Client (Agent Host)
    participant M as StreamableHTTPSessionManager
    participant T as StreamableHTTPServerTransport
    participant E as EventStore
    participant S as ServerSession & LowLevel Server
    participant F as FastMCP Tool & Context

    Note over C,F: 阶段 1: JSON-RPC 2.0 握手与 Mcp-Session-Id 签发
    C->>M: POST /mcp (JSON-RPC initialize, 无 Mcp-Session-Id)
    M->>T: 创建新 Transport 与 session_id, 注册到 _server_instances
    T->>S: 推入 _read_stream_writer (initialize)
    S-->>T: InitializeResult (capabilities + protocolVersion), 状态置为 Initializing
    T-->>C: HTTP 200 (Header: Mcp-Session-Id + MCP-Protocol-Version)
    C->>M: POST /mcp (Header: Mcp-Session-Id, notifications/initialized)
    M->>T: 路由至既有 Transport
    T->>S: 触发 _received_notification -> 状态跃迁为 Initialized
    T-->>C: HTTP 202 Accepted

    Note over C,F: 阶段 2: 单端点 POST SSE 流 + 双向进度与反向 Sampling
    C->>M: POST /mcp (Accept: text/event-stream, tools/call id=42)
    M->>T: 创建 _request_streams["42"] 内存通道并启动 SSE 响应流
    T->>S: 分发 CallToolRequest(id=42) 并绑定 request_ctx
    S->>F: Middleware -> ToolManager -> 注入 Context 执行业务逻辑
    activate F
    F->>S: await ctx.report_progress(30, 100)
    S->>T: SessionMessage(related_request_id="42", notifications/progress)
    T->>E: store_event(stream_id="42", msg) -> event_id="evt-101"
    T-->>C: SSE Chunk (id: evt-101, data: progress 30/100)

    F->>S: await ctx.sample("请总结异常日志") (Server->Client 请求 id=s1)
    S->>T: SessionMessage(related_request_id="42", sampling/createMessage)
    T->>E: store_event(stream_id="42", msg) -> event_id="evt-102"
    T-->>C: SSE Chunk (id: evt-102, data: sampling/createMessage id=s1)
    C->>M: 并发 POST /mcp (Header: Mcp-Session-Id, JSONRPCResponse id=s1)
    M->>T: 识别为 Response, 写入 _read_stream_writer
    T->>S: _receive_loop 匹配 _response_streams["s1"] 唤醒 await ctx.sample()
    T-->>C: HTTP 202 Accepted

    Note over C,F: 阶段 3: 网络闪断 -> Last-Event-ID 增量重放 -> 工具收尾
    F-->>S: 返回 CallToolResult(id=42) (此时客户端原 POST SSE 已断连)
    deactivate F
    S->>T: SessionMessage(related_request_id="42", JSONRPCResponse id=42)
    T->>E: store_event(stream_id="42", msg) -> event_id="evt-103" (落盘暂存)
    C->>M: GET /mcp (Header: Mcp-Session-Id + Last-Event-ID: evt-102)
    M->>T: _handle_get_request -> 检测到 Last-Event-ID 进入 _replay_events
    T->>E: replay_events_after("evt-102", send_callback)
    E-->>T: 仅回调 evt-103 (CallToolResult id=42)
    T-->>C: SSE Chunk (id: evt-103, data: CallToolResult id=42)

    Note over C,F: 阶段 4: 显式会话销毁
    C->>M: DELETE /mcp (Header: Mcp-Session-Id)
    M->>T: _handle_delete_request -> terminate() 关闭所有通道并移除实例
    T-->>C: HTTP 200 OK (后续携带旧 Session-Id 请求一律返回 HTTP 404)
```

### 2.4 `ServerSession` 握手状态机与传输生命周期图

```mermaid
stateDiagram-v2
    [*] --> NotInitialized: 创建 ServerSession 与 Transport
    NotInitialized --> Initializing: 收到 initialize 请求 (协议版本协商成功)
    NotInitialized --> RejectedError: 收到非 initialize/ping 请求 (抛出 RuntimeError)
    RejectedError --> NotInitialized: 返回 JSON-RPC Invalid Request 错误
    Initializing --> Initialized: 收到 notifications/initialized 通知
    Initializing --> RejectedError: 握手未完成前收到 tools/call 等业务请求
    Initialized --> Initialized: 正常处理 tools/call & resources/read & 双向 Sampling/Progress
    Initialized --> Replaying: 收到 GET /mcp 携带 Last-Event-ID
    Replaying --> Initialized: EventStore 重放完毕并切回实时推送
    Initialized --> Terminated: 收到 DELETE /mcp 或超过 Idle Timeout 或服务端关闭
    NotInitialized --> Terminated: 握手超时或传输层异常断开
    Terminated --> [*]: 释放 _request_streams 与 AnyIO TaskGroup
```

---

## 三、核心数据结构、状态机与关键调用链

### 3.1 核心源码模块、数据结构与方法签名全景表

以下所有文件路径、类名、核心字段与方法签名均严格对应真实源码，避免任何概念混用：

| 源码文件路径 | 核心类 / 符号 | 关键内部字段 / 数据结构 | 核心方法签名与职责 |
| :--- | :--- | :--- | :--- |
| `src/mcp/shared/session.py` | `BaseSession` | `_read_stream`, `_write_stream`, `_request_id: int`, `_response_streams: dict[RequestId, MemoryObjectSendStream]`, `_progress_callbacks`, `_in_flight: dict[RequestId, RequestResponder]` | `async def _receive_loop()`: 后台单协程读取入站流并分流响应/请求/通知；`async def send_request(request, result_type, request_read_timeout_seconds, progress_callback)`: 分配 ID、注册 `_response_streams`、发送并 `await` 响应 |
| `src/mcp/shared/message.py` | `SessionMessage`, `ServerMessageMetadata` | `message: JSONRPCMessage`, `metadata: ServerMessageMetadata \| ClientMessageMetadata \| None`; 其中 `ServerMessageMetadata` 含 `related_request_id: RequestId \| None`、`request_context` | **跨层关联粘合剂**：`related_request_id` 告诉 `StreamableHTTPServerTransport` 某条 Progress 通知或 Sampling 请求应路由回哪个 POST SSE 流，而非发往全局 GET 流 |
| `src/mcp/server/session.py` | `ServerSession`, `InitializationState` | `_initialization_state: InitializationState` (`NotInitialized=1`, `Initializing=2`, `Initialized=3`), `_client_params: InitializeRequestParams \| None`, `_init_options: InitializationOptions` | `async def _received_request(responder)`: 强校验握手状态，处理 `InitializeRequest` 协商 `protocolVersion` 与 `capabilities`；`async def create_message(...)`: 发起反向 Sampling；`async def send_progress_notification(...)`: 下推进度 |
| `src/mcp/server/lowlevel/server.py` | `Server`, `request_ctx` | `request_handlers: dict[type, Callable]`, `notification_handlers: dict[type, Callable]`, 全局 `request_ctx: ContextVar[RequestContext]` | `@server.call_tool()` / `@server.list_tools()` 装饰器注册底层协议 Handler；`async def _handle_request(...)`: 在 `request_ctx.set(...)` 作用域内执行业务回调并捕获 `McpError` |
| `src/mcp/server/streamable_http.py` | `StreamableHTTPServerTransport`, `EventStore` | `mcp_session_id: str \| None`, `is_json_response_enabled: bool`, `_event_store: EventStore \| None`, `_request_streams: dict[RequestId, tuple[SendStream, ReceiveStream]]`, `GET_STREAM_KEY = "_GET_stream"`, `_terminated: bool`, `_security_middleware` | `async def handle_request(scope, receive, send)`: ASGI 入口分流 POST/GET/DELETE；`async def _handle_post_request(...)` / `_handle_get_request(...)` / `_handle_delete_request(...)` / `_replay_events(...)`；`async def connect()`: 暴露 `(read_stream, write_stream)` 并启动 `_message_router` |
| `src/mcp/server/streamable_http_manager.py` | `StreamableHTTPSessionManager` | `app: MCPServer`, `event_store: EventStore \| None`, `json_response: bool`, `stateless: bool`, `_server_instances: dict[str, StreamableHTTPServerTransport]`, `_task_group: TaskGroup \| None`, `_session_creation_lock: anyio.Lock` | `async def run()`: 在 ASGI lifespan 中拉起持久 `TaskGroup`；`async def handle_request(scope, receive, send)`: 依据 `stateless` 分流 `_handle_stateless_request` 与 `_handle_stateful_request` |
| `src/mcp/server/transport_security.py` | `TransportSecuritySettings`, `TransportSecurityMiddleware` | `enable_dns_rebinding_protection: bool`, `allowed_hosts: list[str]`, `allowed_origins: list[str]` | `async def validate_request(request, is_post)`: 校验 HTTP `Host` 与 `Origin` 头（含端口通配 `localhost:*`），拦截恶意网页发起的本地 MCP DNS Rebinding 攻击 |
| `src/mcp/server/fastmcp/utilities/func_metadata.py` | `FuncMetadata`, `ArgModelBase` | `arg_model: type[ArgModelBase]`, `output_schema: dict \| None`, `wrap_output: bool` | `func_metadata(func, skip_names=...)`: 利用 `inspect.signature` + `typing.get_type_hints` + `pydantic.create_model` 动态构造参数校验模型；`pre_parse_json(data)` 修复字符串化 JSON；`call_fn_with_arg_validation(...)` 执行校验与调用 |
| `src/mcp/server/auth/middleware/bearer_auth.py` | `BearerAuthBackend`, `RequireAuthMiddleware` | `token_verifier: TokenVerifier`, `required_scopes: list[str]`, `resource_metadata_url: str \| None` | 从 `Authorization: Bearer` 提取令牌、调用 `verify_token` 校验签名/过期/Scope；失败时返回 HTTP 401 并附带符合 RFC 9728 的 `WWW-Authenticate: Bearer resource_metadata=...` 头 |
| `src/fastmcp/tools/tool.py` & `tool_manager.py`（FastMCP 2.x） | `FunctionTool`, `ParsedFunction`, `ToolManager` | `_tools: dict[str, Tool]`, `mask_error_details: bool`, `parameters: dict[str, Any]`, `output_schema: dict[str, Any] \| None`, `serializer` | `FunctionTool.from_function(fn, ...)` 通过 `ParsedFunction.from_function` 剔除 `Context` 参数、压缩 Schema；`ToolManager.call_tool(key, arguments)` 统一执行并按 `mask_error_details` 隔离敏感堆栈 |
| `src/fastmcp/server/middleware/middleware.py`（FastMCP 2.x） | `Middleware`, `MiddlewareContext` | `message`, `fastmcp_context`, `source` (`client`/`server`), `type` (`request`/`notification`), `method`, `timestamp` | `async def __call__(context, call_next)`: 按 `method` 精细分发至 `on_message` → `on_request` → `on_call_tool` / `on_list_tools` / `on_read_resource` / `on_get_prompt` |
| `src/fastmcp/server/auth/oauth_proxy.py`（FastMCP 2.x） | `OAuthProxy` | `upstream_authorization_endpoint`, `upstream_token_endpoint`, `upstream_client_id`, `upstream_client_secret`, `token_verifier`, `jwt_issuer` | 对 MCP 客户端暴露完整的 OAuth 2.1 + DCR（`/register`）+ PKCE 接口，对上游非 DCR IdP 仅用固定 Client ID/Secret 换取令牌并签发受控代理 Token |

### 3.2 四条核心主干调用链逐层穿透

#### 调用链 A：JSON-RPC 2.0 握手与能力协商（`initialize` → `notifications/initialized`）

为什么 MCP 强制要求两阶段握手，而不是收到第一个 `tools/call` 直接执行？因为 MCP 是**对称双向能力协议**——客户端与服务端必须先对齐三件事：（1）`protocolVersion`（如 `2025-03-26`、`2025-06-18`、`2025-11-25`，若客户端版本不受支持，服务端按规范返回自己支持的最新版本供客户端决定降级或断开）；（2）双方 `capabilities`（客户端是否支持 `sampling`、`roots`、`elicitation`；服务端是否支持 `tools.listChanged`、`resources.subscribe`、`logging`、`prompts`）；（3）传输层会话锚点（在有状态 Streamable HTTP 下由首个 `initialize` 响应头下发 `Mcp-Session-Id`）。

在源码中的真实执行栈如下：
1. **ASGI 入口（`StreamableHTTPSessionManager._handle_stateful_request`）**：检查请求头 `mcp-session-id`。若为空且 `method == "POST"`，允许进入新建会话分支（通过 `_session_creation_lock` 保护并检查并发会话上限），生成密码学安全随机 `mcp_session_id = uuid4().hex`，构造 `StreamableHTTPServerTransport(mcp_session_id=...)`，并在持久化 `self._task_group` 中拉起后台协程运行 `self.app.run(read_stream, write_stream, init_options)`。
2. **传输层合法性校验（`StreamableHTTPServerTransport._handle_post_request`）**：
   - 先过 `TransportSecurityMiddleware.validate_request` 校验 `Host` 与 `Origin`；
   - 校验 `Accept` 请求头必须同时声明支持 `application/json` 与 `text/event-stream`（MCP 2025-03-26+ 规范硬要求，不满足直接返 `406 Not Acceptable`）；
   - 校验 `Content-Type` 必须为 `application/json`（否则返 `415 Unsupported Media Type`）；
   - 反序列化 JSON-RPC 载荷，若尚未初始化且载荷不是 `InitializeRequest`，直接拒绝对话，避免恶意探测消耗会话槽位。
3. **会话层状态跃迁（`ServerSession._received_request`）**：
   - 收到 `InitializeRequest` 时，检查当前 `_initialization_state` 必须为 `NotInitialized`，将其置为 `Initializing`；
   - 缓存 `self._client_params = params`（后续 `ctx.session.check_client_capability(...)` 均读此字段，例如在调用 `ctx.sample()` 前判断客户端是否声明了 `capabilities.sampling`）；
   - 比对 `params.protocolVersion in SUPPORTED_PROTOCOL_VERSIONS`，构造 `InitializeResult(protocolVersion=..., capabilities=self._init_options.capabilities, serverInfo=...)` 通过 `responder.respond(...)` 写回 `_write_stream`。
4. **响应头注入与握手收口**：
   - `StreamableHTTPServerTransport` 收到 `InitializeResult` 对应的出站消息时，在 HTTP 200 响应头写入 `Mcp-Session-Id: <uuid>`；
   - 客户端解析 `InitializeResult` 后，立即发回一条携带 `Mcp-Session-Id` 的 `POST /mcp`（正文为 `notifications/initialized`，无 `id` 字段）；
   - `StreamableHTTPServerTransport` 识别为纯 Notification，不创建响应 SSE 流，推入 `_read_stream_writer` 后立刻返回 `HTTP 202 Accepted`；
   - `ServerSession._received_notification` 收到 `InitializedNotification`，将 `_initialization_state` 置为 `Initialized`。至此全双工业务 RPC 通道正式解锁。

> **2026 协议演进锚点**：在 MCP `2025-06-18` 起，除 `initialize` 之外的每次后续 HTTP 请求都必须携带 `MCP-Protocol-Version` 头；而在 2026 年大规模云原生无状态实践中，主流服务端开启 `stateless_http=True`（以及 MCP 2026 无状态 Streamable HTTP 演进方向），此时 `StreamableHTTPSessionManager._handle_stateless_request` 为每个 HTTP POST 请求动态创建一次性 `Transport` + `ServerSession` 并在请求结束即销毁，跳过跨请求的 `Mcp-Session-Id` 状态驻留，从而允许 K8s Deployment 背后直接挂标准无粘性 Round-Robin L7 负载均衡器。

#### 调用链 B：Streamable HTTP 单端点多路复用与 `related_request_id` 路由闭环

这是 MCP Python SDK 中**工程含金量最高、也最容易写出死锁与串包 Bug** 的核心链路。在 `stdio` 中只有一对 `(stdin, stdout)`，所有消息天然顺序串行；但在 Streamable HTTP 中，同一个客户端会话下可能同时存在：
- 1 条长期挂起监听主动推送的 `GET /mcp` 独立 SSE 流；
- $`M`$ 条并发执行中的 `POST /mcp` 请求（每个 `tools/call` 都可能升级为独立的 SSE 流，在其最终 `JSONRPCResponse` 返回前中途穿插多条 `notifications/progress`、`notifications/message` 甚至反向 `sampling/createMessage` 请求）。

`StreamableHTTPServerTransport` 用了一个极其优雅的双通道模型解决路由问题：
1. **入站汇总（多 HTTP → 单 AnyIO 流）**：无论是 `POST /mcp` 的新请求、通知，还是客户端对服务端 Sampling 请求的回包 `JSONRPCResponse`，全部包装为 `SessionMessage(message=..., metadata=ServerMessageMetadata(request_context=http_request))`，统一写入 `self._read_stream_writer`，由 `BaseSession._receive_loop` 单点消费，彻底避免多协程并发操作会话状态的竞态。
2. **出站分流（单 AnyIO 流 → 多 HTTP 响应流）**：
   - 每当 `_handle_post_request` 收到一条带 `id` 的 `JSONRPCRequest`（设 `req_id = str(msg.id)`），就在 `self._request_streams[req_id]` 注册一对专属 `anyio.create_memory_object_stream`（发送端留给路由协程，接收端交给当前 HTTP POST 的 `EventSourceResponse` 或 JSON 等待器）；
   - 当 `_handle_get_request` 建立独立监听流时，在 `self._request_streams[GET_STREAM_KEY]`（即 `"_GET_stream"`）注册专属内存流；若该键已存在则直接返回 `409 Conflict`（同一会话禁止双开两个独立 GET SSE 流导致推送分裂）；
   - `connect()` 启动的后台路由协程 `_message_router` 持续从 `self._write_stream_reader` 拉取出站 `SessionMessage`：
     - **规则 1（响应归位）**：若消息是 `JSONRPCResponse` 或 `JSONRPCError`，其 `target_request_id = str(msg.id)`，精准路由到 `_request_streams[target_request_id]`，写入后随即关闭该请求流并从字典中 `pop` 清理，触发客户端该次 POST SSE 流优雅结束（EOF）；
     - **规则 2（关联中途消息搭便车）**：若消息是 `JSONRPCNotification`（如进度条）或服务端发出的 `JSONRPCRequest`（如 Sampling），且 `session_message.metadata.related_request_id` 非空，则路由到 `_request_streams[related_request_id]`——也就是**复用当前正在等待工具结果的那个 POST SSE 连接**！
     - **规则 3（无关联主动推送走独立 GET）**：若消息无 `related_request_id`（例如后台定时任务触发的 `notifications/tools/list_changed`），则路由到 `_request_streams[GET_STREAM_KEY]`；若客户端未打开 GET SSE 流且配置了 `EventStore`，仍会先 `store_event(GET_STREAM_KEY, msg)` 留存供重连回放，否则安全丢弃避免阻塞路由协程。
3. **断点持久化（`EventStore` 钩子）**：在任何消息推送给 SSE 编码器之前，若 `self._event_store` 非空，先执行 `event_id = await self._event_store.store_event(stream_id, message)`，把返回的 `event_id` 写入 SSE 帧的 `id: <event_id>\n` 字段。当客户端因网络抖动重连并携带 `Last-Event-ID: <event_id>` 发起 `GET /mcp` 时，`_replay_events` 调用 `self._event_store.replay_events_after(last_event_id, send_callback)`，按原始顺序重放该流在此之后所有未送达的消息（甚至包括在断网瞬间已经算完的最终 `CallToolResult`！）。

#### 调用链 C：Python 函数签名 → `FuncMetadata` / `ParsedFunction` → JSON Schema 反射与执行

当开发者写下 `@mcp.tool()` 装饰一个业务函数时，在服务启动注册期（Cold Path）与请求调用期（Hot Path）发生完全分离的两阶段动作：

- **注册期（Cold Path，仅执行 1 次，零运行期反射损耗）**：
  1. `find_context_parameter(fn)` 遍历 `inspect.signature(fn).parameters` 与 `typing.get_type_hints(fn, include_extras=True)`，识别标注为 `Context`（或其 `Annotated` 包装、子类）的参数名，将其加入 `skip_names` 列表——**确保 `Context` 绝对不会暴露进发给 LLM 的 `inputSchema` 中**；
  2. `func_metadata(fn, skip_names=...)`（在 FastMCP 2.x 中由 `ParsedFunction.from_function` 封装）检查是否非法使用了 `*args` / `**kwargs`（MCP 工具要求确定性 JSON Schema，默认禁止未声明的变长位置/关键字参数）；
  3. 对每个业务参数提取类型注解与默认值，构建 `field_definitions` 传给 `pydantic.create_model(f"{fn.__name__}Arguments", __base__=ArgModelBase, **field_definitions)`；
  4. 调用 `arg_model.model_json_schema()` 生成标准 JSON Schema；在 FastMCP 2.x 中额外经过 `utilities/json_schema.py` 的 `compress_schema(...)` 裁剪冗余 `$defs`、合并无意义的 `title` 字段，直接削减发给 LLM 的 Prompt Token 数；
  5. 若函数声明了非 `None` / 非基础文本的返回类型注解（如 Pydantic `BaseModel`、`TypedDict`、`dataclass`、或 `dict[str, Any]`），在 MCP `2025-06-18`+ 规范下同步解析生成 `outputSchema`；若返回类型为原始标量/列表（非 JSON Object），自动包裹一层 `{"result": ...}` 并标记 `x-fastmcp-wrap-result: true` 以符合 JSON Schema 顶层必须为 `object` 的规范约束。

- **调用期（Hot Path，每次 `tools/call` 执行）**：
  1. `lowlevel.Server` 收到 `CallToolRequest(name, arguments)`，在 `request_ctx` 上下文内派发至 FastMCP；
  2. FastMCP 2.x 依次穿过注册的 `Middleware` 洋葱链（`on_message` → `on_request` → `on_call_tool`）；
  3. `ToolManager.call_tool` 定位 `FunctionTool`，进入 `FuncMetadata.pre_parse_json(arguments)`：针对大模型高频输出“把 list/dict 参数套成字符串”（例如传 `{"ids": "[1, 2, 3]"}` 而非 `{"ids": [1, 2, 3]}`）的经典顽疾，逐字段比对目标字段 schema 类型，若目标非 `str` 但入参是 `str`，尝试 `json.loads` 预解析；
  4. 调用 `arg_model.model_validate(pre_parsed)` 完成强类型校验与类型强制转换（如 ISO 字符串转 `datetime`、枚举校验）；
  5. `inject_context` 动态实例化轻量 `Context(request_context=request_ctx.get(), fastmcp=self)` 注入到 `context_kwarg`；
  6. 判断 `inspect.iscoroutinefunction(fn)`：异步函数直接 `await fn(**kwargs)`；同步函数（需特别留意不同版本与框架实现差异，详见第五章 P0-2）执行调用；
  7. 返回值归一化为 `ToolResult`（同时输出向后兼容的 `content: list[TextContent | ImageContent | EmbeddedResource]` 与新规范的 `structuredContent: dict`）；若抛出异常，业务显式抛出的 `ToolError` 原文透传给 LLM 以便其自我纠错，未知系统异常在 `mask_error_details=True` 下被脱敏为通用错误字符串并标记 `isError=True`，防止数据库密码或内网 IP 泄露进 LLM 上下文。

#### 调用链 D：OAuth 2.1 鉴权与 `ContextVar` 跨层透传链路

1. **未授权发现（RFC 9728）**：未携带令牌的客户端访问 `POST /mcp` → `RequireAuthMiddleware` 拦截并返回 `HTTP 401 Unauthorized` + 响应头 `WWW-Authenticate: Bearer resource_metadata="/.well-known/oauth-protected-resource"`；
2. **元数据发现与动态注册**：客户端读取受保护资源元数据获取 `authorization_servers` 地址 → 再查 `/.well-known/oauth-authorization-server`（RFC 8414）→ 若客户端未预注册，则调用 `/register`（RFC 7591 DCR）获取 `client_id`；若上游 IdP（如 GitHub、飞书）不支持 DCR，FastMCP 2.x 的 `OAuthProxy` 直接接管 `/register`、`/authorize`、`/token` 端点，对下呈现合规 OAuth 2.1 + PKCE（S256），对上复用企业预置静态凭据完成授权码交换；
3. **令牌校验与上下文绑定**：携带 `Authorization: Bearer <jwt>` 的请求到达 ASGI 层 → `BearerAuthBackend.authenticate` 调用 `TokenVerifier.verify_token(token)`（执行 JWKS 验签、`exp`/`nbf` 时效检查、`iss` 签发者校验以及 **RFC 8707 `aud` 目标资源受众绑定**）→ 验证通过生成 `AccessToken(token, client_id, scopes, expires_at, resource)` → `AuthContextMiddleware` 将 `AuthenticatedUser` 写入 `auth_context_var`（`ContextVar`）；
4. **工具内零耦合读取与细粒度鉴权**：`RequireAuthMiddleware` 先执行全局基础 Scope 校验；进入 FastMCP 2.x 后，协议级 `Middleware` 或工具内部通过 `get_access_token()` 读取 `auth_context_var.get()`，针对具体工具参数执行行级/资源级 ABAC 鉴权（例如校验当前 JWT 的 `sub` 用户是否拥有 `order_id` 所属租户的操作权限），全程无需在工具函数签名中显式传递 `token: str` 参数，杜绝 LLM 在推理过程中接触或篡改用户凭证。

#### 调用链 E：`ResourceManager` URI 模板路由与 `PromptManager` 参数渲染链路

除最常用的 `tools/call` 外，MCP 协议中另外两大核心原语 `Resources`（只读上下文数据面，由应用/模型按 URI 拉取）与 `Prompts`（服务端托管的结构化提示词模板）在 FastMCP 2.x 源码中由 `ResourceManager` 与 `PromptManager` 分别托管，具备与 `ToolManager` 明显不同的匹配与路由特征：

1. **静态资源优先 + 模板正则回退（`ResourceManager.get_resource`）**：
   - 当开发者通过 `@mcp.resource("config://app/version")` 注册无花括号占位符的 URI 时，FastMCP 将其登记为 `FunctionResource` 存入 `self._resources[uri]`，运行时 $`O(1)`$ 哈希直达；
   - 当 URI 包含 `{tenant_id}`、`{path*}` 等 RFC 6570 简化模板占位符（如 `@mcp.resource("repo://{org}/{name}/readme")`）时，登记为 `FunctionResourceTemplate` 存入 `self._templates`，在注册期编译为带命名捕获组的正则表达式，并在 `read_resource(uri)` 命中时自动抽取路径变量、经 `FuncMetadata` 做类型强转（如把字符串 `"42"` 转为 `int`）并注入 `Context` 后调用底层函数；
   - **企业安全红线**：路径模板参数属于不可信用户输入（尤其含通配段 `{filepath*}` 时），若业务函数直接拿捕获变量拼接本地路径或对象存储 Key，极易引发越权读文件；必须在 `on_read_resource` Middleware 中校验 `tenant_id` 与当前 `AccessToken` 归属一致。
2. **动态订阅与变更通知**：若服务端在初始化能力声明 `resources.subscribe = True`，客户端可发送 `resources/subscribe(uri)`；当后端配置或知识库更新时，服务端调用 `ctx.session.send_resource_updated(uri)` 经 `GET_STREAM_KEY` 独立 SSE 通道向订阅会话下发 `notifications/resources/updated`，客户端按需重新 `resources/read` 拉取最新快照（拉模式避免推送超大二进制载荷阻塞 SSE 通道）。
3. **提示词模板渲染（`PromptManager.render_prompt`）**：`@mcp.prompt()` 同样复用 `FuncMetadata` 提取参数定义暴露给 `prompts/list`；但按 MCP 规范，`prompts/get` 传入的 `arguments` 字段类型永远是 `dict[str, str]`（全字符串字典），因此 FastMCP 2.x 在调用 `FunctionPrompt.render(arguments)` 时专门依赖 `pre_parse_json` + Pydantic 类型强转将字符串参数安全还原为函数声明的 `int`/`bool`/`list` 类型，并将返回值统一归一化为 `list[PromptMessage]`（含 `role: "user" | "assistant"` 与 `TextContent`/`EmbeddedResource`）。

---

## 四、核心热路径源码深拆与最小可运行等价验真

本节选取大厂二三面最高频的 **三大底层热路径** 进行源码级深拆，并提供 **两段完全独立、零第三方依赖、可在 Python 3.11+ 直接运行并通过全量不变量断言的最小忠实等价实现**。

### 4.1 热路径 1 与 2 深拆：Streamable HTTP 单端点双向复用、握手状态机与 `EventStore` 重放

#### 源码级核心难点剖析
在读 `src/mcp/server/streamable_http.py` 与 `src/mcp/shared/session.py` 时，初学者极易忽略四个决定线上稳定性的关键设计细节：

1. **为何“工具执行中途调用 `ctx.sample()`”不会发生经典 RPC 死锁？**
   - 设想客户端发出 `tools/call (id=42)` 后正在等待响应，此时服务端工具代码内 `await ctx.sample(...)` 向客户端发出 `sampling/createMessage (id=s1)` 并阻塞等待 `s1` 的回包。
   - **不死锁的两个充要条件**：
     - **服务端侧**：`BaseSession._receive_loop` **绝不在主循环内 `await` 业务 Handler**，而是用 `task_group.start_soon` 异步派生独立协程执行 `call_tool`。因此当工具协程挂起在 `await self._response_streams["s1"].receive()` 时，`_receive_loop` 依然保持自由运转，随时可以读取客户端经新 `POST /mcp` 发回的 `JSONRPCResponse(id="s1")` 并唤醒工具协程！
     - **传输层与客户端侧**：在 Streamable HTTP 中，若开启 `json_response=True`（纯单次 JSON 响应模式），服务端无法在 `tools/call` 结束前把 `sampling/createMessage` 推送给客户端（除非客户端已开启独立 `GET /mcp` SSE 流）；而在默认 SSE 流模式（`json_response=False`）下，`StreamableHTTPServerTransport` 通过 `ServerMessageMetadata.related_request_id = "42"` 把 `sampling/createMessage` 直接作为一条 SSE Event 写入当前挂起的 `POST /mcp` 响应流，客户端读取 SSE 流时并发处理该反向请求，再用一条独立的 `POST /mcp` 把 `JSONRPCResponse(id="s1")` 送回服务端（服务端返回 `202 Accepted`）。这就是单端点全双工的精髓。
2. **`EventStore` 的 Stream 隔离不变量**：
   - `replay_events_after(last_event_id, send_callback)` 必须只重放与 `last_event_id` 属于**同一个 `stream_id`** 的后续事件，绝不能把 `req_id="41"` 的进度事件错播到 `req_id="42"` 的重连流中！
   - 生产环境中若直接用 Demo 级无界内存 dict 做 `EventStore`，每条大体积 `CallToolResult`（例如几 MB 的 SQL 查询结果或 Base64 图片）都会永久滞留内存直至 OOM。正确实现必须按 `(stream_id)` 施加 **单流最大事件数 + 字节上限 + TTL 滑动淘汰**，或者在多副本集群下改用 Redis Stream（`XADD` / `XRANGE` + `MAXLEN ~` + `EXPIRE`）。
3. **DNS Rebinding 攻击面与 `TransportSecurityMiddleware`**：
   - 本地开发或内网 Agent Host 常把 MCP Server 监听在 `127.0.0.1:8000` 且未开启 OAuth。攻击者只需诱导用户浏览器打开一个恶意网页，通过 DNS 重绑定将恶意域名解析到 `127.0.0.1`，浏览器即携带恶意 `Host` 与 `Origin` 头向本地 `/mcp` 发起 `POST` 调用高危本地工具（读 SSH 私钥、执行 Shell）。
   - `src/mcp/server/transport_security.py` 通过强制校验 `Host` 必须命中 `allowed_hosts`（默认仅本地回环 `127.0.0.1:*`、`localhost:*`、`[::1]:*`）且存在 `Origin` 头时必须命中 `allowed_origins`，在协议解析之前直接以 HTTP 421/403 阻断。
4. **有状态 vs 无状态（`stateless_http=True`）的语义取舍**：
   - 开启 `stateless_http=True` 时，每次 `POST /mcp` 都是独立生命周期的瞬态 `StreamableHTTPServerTransport` + `ServerSession`：换取了无限水平扩容与零粘性路由，但天然牺牲了需要跨请求长连接状态的能力（例如 `GET /mcp` 独立主动推送、跨断线 `Last-Event-ID` 内存重放、以及多轮隐式会话缓存）。2026 年大型互联网平台普遍采用“**无状态数据面为主 + 异步任务 ID / Redis EventStore 承接长耗时工具**”的混合范式。

#### 最小可运行等价实现 1：Streamable HTTP 单端点多路复用 + `InitializationState` 状态机 + `EventStore` 断线重放引擎

下面这段完整 Python 3.11 代码无需任何外部库，忠实等价复现 `ServerSession` 握手状态机、`BaseSession` 异步非阻塞分发（验证工具内反向 `sampling/createMessage` 零死锁）、`StreamableHTTPServerTransport` 的 `_request_streams` + `GET_STREAM_KEY` 路由、`EventStore` 断线精确重放、`stateless_http` 无状态模式以及 `TransportSecurityMiddleware` DNS Rebinding 防护：

```python
"""最小忠实等价实现 1:
MCP Streamable HTTP 单端点双向复用、JSON-RPC 2.0 握手状态机、
反向 Sampling 非阻塞闭环、EventStore Last-Event-ID 断线重放与 DNS Rebinding 防护。
可直接通过 python 运行并验证 7 项核心不变量。
"""
from __future__ import annotations

import asyncio
import json
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Awaitable, Callable


GET_STREAM_KEY = "_GET_stream"
MCP_SESSION_ID_HEADER = "mcp-session-id"
LAST_EVENT_ID_HEADER = "last-event-id"
MCP_PROTOCOL_VERSION_HEADER = "mcp-protocol-version"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2025-06-18", "2025-11-25")


class InitializationState(IntEnum):
    NOT_INITIALIZED = 1
    INITIALIZING = 2
    INITIALIZED = 3


@dataclass(frozen=True)
class EventMessage:
    message: dict[str, Any]
    event_id: str


@dataclass(frozen=True)
class SessionMessage:
    message: dict[str, Any]
    related_request_id: str | None = None


@dataclass
class HTTPRequest:
    method: str
    headers: dict[str, str]
    body: dict[str, Any] | None = None


@dataclass
class HTTPResponse:
    status_code: int
    headers: dict[str, str] = field(default_factory=dict)
    json_body: dict[str, Any] | None = None
    sse_events: list[EventMessage] = field(default_factory=list)


class BoundedInMemoryEventStore:
    """等价于 mcp.server.streamable_http.EventStore，增加单流有界淘汰防止 OOM。"""

    def __init__(self, max_events_per_stream: int = 128) -> None:
        self._max_events = max_events_per_stream
        self._streams: dict[str, deque[EventMessage]] = {}
        self._event_to_stream: dict[str, str] = {}
        self._seq = 0

    async def store_event(self, stream_id: str, message: dict[str, Any]) -> str:
        self._seq += 1
        event_id = f"evt-{self._seq}"
        buf = self._streams.setdefault(stream_id, deque())
        if len(buf) >= self._max_events:
            evicted = buf.popleft()
            self._event_to_stream.pop(evicted.event_id, None)
        buf.append(EventMessage(message=message, event_id=event_id))
        self._event_to_stream[event_id] = stream_id
        return event_id

    async def replay_events_after(
        self,
        last_event_id: str,
        send_callback: Callable[[EventMessage], Awaitable[None]],
    ) -> str | None:
        stream_id = self._event_to_stream.get(last_event_id)
        if stream_id is None:
            return None
        buf = self._streams.get(stream_id, deque())
        found = False
        for evt in list(buf):
            if found:
                await send_callback(evt)
            elif evt.event_id == last_event_id:
                found = True
        return stream_id


class TransportSecurityGuard:
    """等价于 mcp.server.transport_security.TransportSecurityMiddleware。"""

    def __init__(
        self,
        allowed_hosts: tuple[str, ...] = ("127.0.0.1:8000", "localhost:8000"),
        allowed_origins: tuple[str, ...] = ("localhost:8000", "127.0.0.1:8000"),
    ) -> None:
        self._allowed_hosts = set(allowed_hosts)
        self._allowed_origins = set(allowed_origins)

    def validate(self, req: HTTPRequest) -> tuple[bool, int, str]:
        lower_h = {k.lower(): v for k, v in req.headers.items()}
        host = lower_h.get("host", "")
        if host not in self._allowed_hosts:
            return False, 421, f"DNS rebinding blocked: invalid Host '{host}'"
        origin = lower_h.get("origin")
        if origin is not None and origin not in self._allowed_origins:
            return False, 403, f"DNS rebinding blocked: invalid Origin '{origin}'"
        return True, 200, "ok"


class MinimalServerSession:
    """等价于 BaseSession + ServerSession：非阻塞 _receive_loop + InitializationState + 反向 Sampling。"""

    def __init__(
        self,
        read_queue: asyncio.Queue[SessionMessage | None],
        write_queue: asyncio.Queue[SessionMessage | None],
        tool_runner: Callable[[str, dict[str, Any], "MinimalServerSession", str], Awaitable[dict[str, Any]]],
        stateless: bool = False,
    ) -> None:
        self._read_q = read_queue
        self._write_q = write_queue
        self._tool_runner = tool_runner
        self._stateless = stateless
        self.state = InitializationState.INITIALIZED if stateless else InitializationState.NOT_INITIALIZED
        self.negotiated_version: str = SUPPORTED_PROTOCOL_VERSIONS[-1]
        self.client_capabilities: dict[str, Any] = {}
        self._next_server_req_id = 0
        self._pending_responses: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._loop_task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._loop_task = asyncio.create_task(self._receive_loop())

    async def stop(self) -> None:
        await self._read_q.put(None)
        if self._loop_task:
            await self._loop_task
        for t in list(self._bg_tasks):
            t.cancel()
        if self._bg_tasks:
            await asyncio.gather(*self._bg_tasks, return_exceptions=True)

    async def _receive_loop(self) -> None:
        while True:
            item = await self._read_q.get()
            if item is None:
                break
            msg = item.message
            # 1. 客户端回传的 JSONRPCResponse / JSONRPCError：唤醒挂起的反向请求 Future
            if "method" not in msg and "id" in msg:
                fut = self._pending_responses.pop(str(msg["id"]), None)
                if fut and not fut.done():
                    fut.set_result(msg)
                continue
            # 2. 客户端 Notification（无 id）
            if "id" not in msg:
                await self._handle_notification(msg)
                continue
            # 3. 客户端 Request：必须 spawn 异步任务，绝不阻塞 _receive_loop，防止反向 Sampling 死锁
            task = asyncio.create_task(self._dispatch_request(msg))
            self._bg_tasks.add(task)
            task.add_done_callback(self._bg_tasks.discard)

    async def _handle_notification(self, msg: dict[str, Any]) -> None:
        if msg.get("method") == "notifications/initialized":
            if self.state == InitializationState.INITIALIZING:
                self.state = InitializationState.INITIALIZED

    async def _dispatch_request(self, msg: dict[str, Any]) -> None:
        req_id = str(msg["id"])
        method = msg.get("method", "")
        params = msg.get("params") or {}

        if method == "initialize":
            if self.state != InitializationState.NOT_INITIALIZED and not self._stateless:
                await self._send_error(req_id, -32600, "Already initialized")
                return
            self.state = InitializationState.INITIALIZING
            requested_ver = params.get("protocolVersion", SUPPORTED_PROTOCOL_VERSIONS[-1])
            self.negotiated_version = (
                requested_ver if requested_ver in SUPPORTED_PROTOCOL_VERSIONS else SUPPORTED_PROTOCOL_VERSIONS[-1]
            )
            self.client_capabilities = params.get("capabilities", {})
            await self._write_q.put(
                SessionMessage(
                    message={
                        "jsonrpc": "2.0",
                        "id": msg["id"],
                        "result": {
                            "protocolVersion": self.negotiated_version,
                            "capabilities": {"tools": {"listChanged": True}, "logging": {}},
                            "serverInfo": {"name": "minimal-mcp", "version": "2026.1"},
                        },
                    },
                    related_request_id=req_id,
                )
            )
            return

        if method == "ping":
            await self._write_q.put(
                SessionMessage(message={"jsonrpc": "2.0", "id": msg["id"], "result": {}}, related_request_id=req_id)
            )
            return

        # 强状态机守卫：握手未完成前拒绝业务 RPC
        if self.state != InitializationState.INITIALIZED:
            await self._send_error(req_id, -32602, "Received request before initialization was complete")
            return

        if method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            try:
                result = await self._tool_runner(tool_name, tool_args, self, req_id)
                await self._write_q.put(
                    SessionMessage(
                        message={"jsonrpc": "2.0", "id": msg["id"], "result": result},
                        related_request_id=req_id,
                    )
                )
            except Exception as exc:
                await self._send_error(req_id, -32603, str(exc))
            return

        await self._send_error(req_id, -32601, f"Method not found: {method}")

    async def _send_error(self, req_id: str, code: int, message: str) -> None:
        await self._write_q.put(
            SessionMessage(
                message={"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}},
                related_request_id=req_id,
            )
        )

    async def send_progress(self, related_request_id: str, progress: float, total: float) -> None:
        await self._write_q.put(
            SessionMessage(
                message={
                    "jsonrpc": "2.0",
                    "method": "notifications/progress",
                    "params": {"progress": progress, "total": total},
                },
                related_request_id=related_request_id,
            )
        )

    async def send_sampling_request(self, related_request_id: str, prompt: str) -> dict[str, Any]:
        """服务端在工具执行期间反向请求客户端 LLM Sampling，挂靠到当前 POST SSE 流。"""
        # MCP 规范中 capabilities.sampling 为空对象 {} 即代表支持，不能用 bool(get()) 判空
        if "sampling" not in self.client_capabilities:
            raise RuntimeError("Client did not declare sampling capability")
        self._next_server_req_id += 1
        srv_req_id = f"srv-{self._next_server_req_id}"
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending_responses[srv_req_id] = fut
        await self._write_q.put(
            SessionMessage(
                message={
                    "jsonrpc": "2.0",
                    "id": srv_req_id,
                    "method": "sampling/createMessage",
                    "params": {"messages": [{"role": "user", "content": prompt}], "maxTokens": 128},
                },
                related_request_id=related_request_id,
            )
        )
        return await asyncio.wait_for(fut, timeout=2.0)


class MinimalStreamableHTTPTransport:
    """等价于 mcp.server.streamable_http.StreamableHTTPServerTransport。"""

    def __init__(
        self,
        mcp_session_id: str | None,
        event_store: BoundedInMemoryEventStore | None = None,
        is_json_response_enabled: bool = False,
    ) -> None:
        self.mcp_session_id = mcp_session_id
        self.event_store = event_store
        self.is_json_response_enabled = is_json_response_enabled
        self.read_queue: asyncio.Queue[SessionMessage | None] = asyncio.Queue()
        self.write_queue: asyncio.Queue[SessionMessage | None] = asyncio.Queue()
        self._request_streams: dict[str, asyncio.Queue[EventMessage | None]] = {}
        self._terminated = False
        self._router_task: asyncio.Task[None] | None = None

    def start_router(self) -> None:
        self._router_task = asyncio.create_task(self._message_router())

    async def terminate(self) -> None:
        self._terminated = True
        await self.write_queue.put(None)
        if self._router_task:
            await self._router_task
        for stream_id, q in list(self._request_streams.items()):
            await q.put(None)
        self._request_streams.clear()

    async def _message_router(self) -> None:
        """单出站队列 -> 按 related_request_id / msg.id / GET_STREAM_KEY 精准分流并写 EventStore。"""
        while True:
            item = await self.write_queue.get()
            if item is None:
                break
            msg = item.message
            is_response = "method" not in msg and "id" in msg
            if is_response:
                stream_id = str(msg["id"])
            elif item.related_request_id is not None:
                stream_id = str(item.related_request_id)
            else:
                stream_id = GET_STREAM_KEY

            event_id = ""
            if self.event_store is not None:
                event_id = await self.event_store.store_event(stream_id, msg)
            evt = EventMessage(message=msg, event_id=event_id)

            target_q = self._request_streams.get(stream_id)
            if target_q is not None:
                await target_q.put(evt)
                if is_response:
                    await target_q.put(None)  # 响应送达后关闭该 POST 请求专属流

    async def handle_post(
        self,
        req: HTTPRequest,
        abort_after_events: int | None = None,
        on_sse_event: Callable[[EventMessage], Awaitable[None]] | None = None,
    ) -> HTTPResponse:
        if self._terminated:
            return HTTPResponse(status_code=404, json_body={"error": "Session terminated"})
        payload = req.body or {}
        # Notification 或客户端对服务端反向请求的 Response：立即 202 Accepted
        if "method" not in payload or "id" not in payload:
            await self.read_queue.put(SessionMessage(message=payload))
            return HTTPResponse(status_code=202)

        req_id = str(payload["id"])
        stream_q: asyncio.Queue[EventMessage | None] = asyncio.Queue()
        self._request_streams[req_id] = stream_q
        await self.read_queue.put(SessionMessage(message=payload, related_request_id=req_id))

        headers: dict[str, str] = {}
        if self.mcp_session_id:
            headers[MCP_SESSION_ID_HEADER] = self.mcp_session_id

        collected: list[EventMessage] = []
        try:
            while True:
                evt = await stream_q.get()
                if evt is None:
                    break
                collected.append(evt)
                if on_sse_event is not None:
                    await on_sse_event(evt)
                # 模拟客户端中途网络闪断：主动关闭当前流，后续消息继续落入 EventStore
                if abort_after_events is not None and len(collected) >= abort_after_events:
                    break
        finally:
            self._request_streams.pop(req_id, None)

        if self.is_json_response_enabled and collected:
            headers["content-type"] = "application/json"
            return HTTPResponse(status_code=200, headers=headers, json_body=collected[-1].message)
        headers["content-type"] = "text/event-stream"
        return HTTPResponse(status_code=200, headers=headers, sse_events=collected)

    async def handle_get(self, req: HTTPRequest) -> HTTPResponse:
        if self._terminated:
            return HTTPResponse(status_code=404, json_body={"error": "Session terminated"})
        lower_h = {k.lower(): v for k, v in req.headers.items()}
        last_event_id = lower_h.get(LAST_EVENT_ID_HEADER)
        if last_event_id is not None:
            if self.event_store is None:
                return HTTPResponse(status_code=400, json_body={"error": "Resumability not enabled"})
            replayed: list[EventMessage] = []

            async def _collect(evt: EventMessage) -> None:
                replayed.append(evt)

            stream_id = await self.event_store.replay_events_after(last_event_id, _collect)
            if stream_id is None:
                return HTTPResponse(status_code=404, json_body={"error": "Unknown Last-Event-ID"})
            return HTTPResponse(
                status_code=200,
                headers={"content-type": "text/event-stream"},
                sse_events=replayed,
            )
        if GET_STREAM_KEY in self._request_streams:
            return HTTPResponse(status_code=409, json_body={"error": "Standalone GET stream already active"})
        return HTTPResponse(status_code=200, headers={"content-type": "text/event-stream"})


class MinimalSessionManager:
    """等价于 StreamableHTTPSessionManager：支持有状态池化与 stateless_http=True 无状态模式。"""

    def __init__(
        self,
        tool_runner: Callable[[str, dict[str, Any], MinimalServerSession, str], Awaitable[dict[str, Any]]],
        stateless_http: bool = False,
        enable_event_store: bool = True,
    ) -> None:
        self._tool_runner = tool_runner
        self.stateless_http = stateless_http
        self._enable_event_store = enable_event_store
        self._security = TransportSecurityGuard()
        self._instances: dict[str, tuple[MinimalStreamableHTTPTransport, MinimalServerSession]] = {}

    async def handle_request(
        self,
        req: HTTPRequest,
        abort_after_events: int | None = None,
        on_sse_event: Callable[[EventMessage], Awaitable[None]] | None = None,
    ) -> HTTPResponse:
        ok, code, err = self._security.validate(req)
        if not ok:
            return HTTPResponse(status_code=code, json_body={"error": err})

        if self.stateless_http:
            return await self._handle_stateless(req)

        lower_h = {k.lower(): v for k, v in req.headers.items()}
        sid = lower_h.get(MCP_SESSION_ID_HEADER)

        if req.method == "DELETE":
            if not sid or sid not in self._instances:
                return HTTPResponse(status_code=404, json_body={"error": "Session not found"})
            transport, session = self._instances.pop(sid)
            await session.stop()
            await transport.terminate()
            return HTTPResponse(status_code=200, json_body={"terminated": sid})

        if sid is None:
            if req.method != "POST":
                return HTTPResponse(status_code=400, json_body={"error": "Missing Mcp-Session-Id"})
            sid = uuid.uuid4().hex
            ev_store = BoundedInMemoryEventStore() if self._enable_event_store else None
            transport = MinimalStreamableHTTPTransport(mcp_session_id=sid, event_store=ev_store)
            session = MinimalServerSession(transport.read_queue, transport.write_queue, self._tool_runner)
            transport.start_router()
            session.start()
            self._instances[sid] = (transport, session)
            return await transport.handle_post(req, abort_after_events=abort_after_events, on_sse_event=on_sse_event)

        pair = self._instances.get(sid)
        if pair is None:
            return HTTPResponse(status_code=404, json_body={"error": "Session not found"})
        transport, _ = pair
        if req.method == "POST":
            return await transport.handle_post(req, abort_after_events=abort_after_events, on_sse_event=on_sse_event)
        if req.method == "GET":
            return await transport.handle_get(req)
        return HTTPResponse(status_code=405)

    async def _handle_stateless(self, req: HTTPRequest) -> HTTPResponse:
        if req.method != "POST":
            return HTTPResponse(status_code=405, json_body={"error": "Stateless mode supports POST only"})
        transport = MinimalStreamableHTTPTransport(mcp_session_id=None, event_store=None, is_json_response_enabled=True)
        session = MinimalServerSession(
            transport.read_queue, transport.write_queue, self._tool_runner, stateless=True
        )
        transport.start_router()
        session.start()
        try:
            return await transport.handle_post(req)
        finally:
            await session.stop()
            await transport.terminate()


async def _verify_all_invariants() -> None:
    tool_done_event = asyncio.Event()

    async def sample_aware_tool(
        name: str, args: dict[str, Any], sess: MinimalServerSession, req_id: str
    ) -> dict[str, Any]:
        if name == "diagnose_cluster":
            await sess.send_progress(req_id, 50, 100)
            sampled = await sess.send_sampling_request(req_id, f"Analyze {args['cluster']}")
            # 模拟客户端收到 sampling 之后网络闪断，服务端仍在后台收尾并落库 EventStore
            await asyncio.sleep(0.05)
            tool_done_event.set()
            return {"content": [{"type": "text", "text": f"diagnosis={sampled['result']['text']}"}]}
        return {"content": [{"type": "text", "text": f"echo:{args.get('msg', '')}"}]}

    mgr = MinimalSessionManager(tool_runner=sample_aware_tool, stateless_http=False)
    base_h = {"Host": "127.0.0.1:8000", "Origin": "127.0.0.1:8000"}

    # 不变量 1: DNS Rebinding 攻击拦截
    evil_resp = await mgr.handle_request(
        HTTPRequest("POST", {"Host": "evil.attacker.local"}, {"jsonrpc": "2.0", "id": "0", "method": "ping"})
    )
    assert evil_resp.status_code == 421, f"Expected 421, got {evil_resp.status_code}"

    # 不变量 2: 握手前发起 tools/call 必须被 InitializationState 状态机拒绝
    premature = await mgr.handle_request(
        HTTPRequest("POST", base_h, {"jsonrpc": "2.0", "id": "1", "method": "tools/call", "params": {"name": "echo"}})
    )
    assert premature.sse_events[-1].message["error"]["code"] == -32602
    sid = premature.headers[MCP_SESSION_ID_HEADER]

    # 不变量 3: 完成 initialize -> notifications/initialized 两阶段握手
    init_resp = await mgr.handle_request(
        HTTPRequest(
            "POST",
            {**base_h, MCP_SESSION_ID_HEADER: sid},
            {
                "jsonrpc": "2.0",
                "id": "2",
                "method": "initialize",
                "params": {"protocolVersion": "2025-11-25", "capabilities": {"sampling": {}}},
            },
        )
    )
    assert init_resp.sse_events[0].message["result"]["protocolVersion"] == "2025-11-25"
    ack = await mgr.handle_request(
        HTTPRequest(
            "POST",
            {**base_h, MCP_SESSION_ID_HEADER: sid},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
        )
    )
    assert ack.status_code == 202

    # 不变量 4 & 5: POST SSE 流内穿插 Progress + 反向 Sampling (零死锁)，并模拟第 2 帧后断连 -> Last-Event-ID 增量重放
    async def client_sse_handler(evt: EventMessage) -> None:
        if evt.message.get("method") == "sampling/createMessage":
            # 客户端并发另起一条 POST /mcp 回传 Sampling 响应
            reply = await mgr.handle_request(
                HTTPRequest(
                    "POST",
                    {**base_h, MCP_SESSION_ID_HEADER: sid},
                    {"jsonrpc": "2.0", "id": evt.message["id"], "result": {"text": "kv_cache_oom"}},
                )
            )
            assert reply.status_code == 202

    partial_resp = await mgr.handle_request(
        HTTPRequest(
            "POST",
            {**base_h, MCP_SESSION_ID_HEADER: sid, MCP_PROTOCOL_VERSION_HEADER: "2025-11-25"},
            {
                "jsonrpc": "2.0",
                "id": "42",
                "method": "tools/call",
                "params": {"name": "diagnose_cluster", "arguments": {"cluster": "hz-gpu-01"}},
            },
        ),
        abort_after_events=2,  # 仅收完 progress + sampling 后强制模拟断网
        on_sse_event=client_sse_handler,
    )
    assert len(partial_resp.sse_events) == 2
    assert partial_resp.sse_events[0].message["method"] == "notifications/progress"
    assert partial_resp.sse_events[1].message["method"] == "sampling/createMessage"
    last_seen_id = partial_resp.sse_events[-1].event_id

    # 等待服务端后台完成工具并将最终 CallToolResult 写入 EventStore
    await asyncio.wait_for(tool_done_event.wait(), timeout=1.0)
    await asyncio.sleep(0.02)

    replay_resp = await mgr.handle_request(
        HTTPRequest("GET", {**base_h, MCP_SESSION_ID_HEADER: sid, LAST_EVENT_ID_HEADER: last_seen_id})
    )
    assert replay_resp.status_code == 200
    assert len(replay_resp.sse_events) == 1, "Must replay strictly events AFTER last_event_id with zero duplicates"
    assert replay_resp.sse_events[0].message["id"] == "42"
    assert replay_resp.sse_events[0].message["result"]["content"][0]["text"] == "diagnosis=kv_cache_oom"

    # 不变量 6: DELETE /mcp 彻底清理会话，后续访问返 404
    del_resp = await mgr.handle_request(HTTPRequest("DELETE", {**base_h, MCP_SESSION_ID_HEADER: sid}))
    assert del_resp.status_code == 200
    after_del = await mgr.handle_request(
        HTTPRequest("POST", {**base_h, MCP_SESSION_ID_HEADER: sid}, {"jsonrpc": "2.0", "id": "99", "method": "ping"})
    )
    assert after_del.status_code == 404

    # 不变量 7: stateless_http=True 无需 Mcp-Session-Id 即可直接调用且零状态残留
    stateless_mgr = MinimalSessionManager(tool_runner=sample_aware_tool, stateless_http=True)
    st_resp = await stateless_mgr.handle_request(
        HTTPRequest(
            "POST",
            base_h,
            {"jsonrpc": "2.0", "id": "s1", "method": "tools/call", "params": {"name": "echo", "arguments": {"msg": "ok"}}},
        )
    )
    assert st_resp.status_code == 200 and st_resp.json_body is not None
    assert st_resp.json_body["result"]["content"][0]["text"] == "echo:ok"
    assert MCP_SESSION_ID_HEADER not in st_resp.headers
    assert len(stateless_mgr._instances) == 0
    print("[PASS] Implementation 1: All 7 Streamable HTTP + Session State Machine + EventStore invariants verified!")


if __name__ == "__main__":
    asyncio.run(_verify_all_invariants())
```

---

### 4.2 热路径 3 深拆：Python 签名反射、`pre_parse_json`、`ContextVar` 依赖注入与洋葱中间件沙箱

#### 源码级核心难点剖析
在企业级 FastMCP 服务中，业务研发每天注册成百上千个工具，最容易踩坑的三大底层机制是：

1. **为什么 `pre_parse_json` 必须“按目标字段 Schema 类型条件触发”，而不能无脑 `json.loads`？**
   - 主流大模型在调用带嵌套参数（`list[int]` 或 `dict[str, Any]`）的工具时，尤其在长上下文或中小参数量模型下，经常出现 **双重 JSON 序列化**（Double-encoded JSON）：例如期望 `{"filters": {"env": "prod"}}`，模型实际输出 `{"filters": "{\"env\": \"prod\"}"}`。
   - `FuncMetadata.pre_parse_json` 在校验前扫描 `arg_model.model_fields`：只有当字段对应 JSON Schema 类型不是纯 `string`（或者该字段属于 `array`/`object`/复合模型）且入参当前为 `str` 时，才尝试 `json.loads`；如果目标参数本身就是 `str`（例如 `sql_or_note: str = "[1, 2]"` 或 `order_id: str = "00123"`），则**绝对不能**反序列化，否则 `"00123"` 会被破坏为整数 `123` 导致前导零丢失！
2. **为什么 `Context` 注入与 `get_access_token()` 必须依赖 Python `ContextVar`？**
   - 在 ASGI 异步模型中，一个 Uvicorn Worker 进程的单线程事件循环同时并发服务 500 个租户请求。如果把当前 `AccessToken` 或 `RequestContext` 存在 `self._current_session` 这种实例属性上，只要发生一次 `await`，协程切走就会立刻造成 **A 租户读到 B 租户鉴权令牌的 P0 级越权串台事故**！
   - `ContextVar` 由 Python `asyncio` 在每个 `Task` 调度切换时自动做写时复制（Copy-on-Write）隔离；但要警惕两个隐蔽边界：（a）`asyncio.to_thread(sync_fn)` 在 Python 3.11+ 会自动 `contextvars.copy_context().run(...)` 复制上下文到工作线程，但如果你手写 `ThreadPoolExecutor.submit(fn)` 却忘了 `copy_context().run`，工作线程内的 `get_access_token()` 会瞬间变成 `None`！（b）在后台启动游离任务（`asyncio.create_task`）且跨越当前 HTTP 请求结束时，若原 `Context` 内引用了已关闭的 `request_stream`，异步续写会触发 `ClosedResourceError`。
3. **FastMCP 2.x 洋葱 `Middleware` + RFC 8707 + `mask_error_details` 纵深防御**：
   - OAuth 2.1 的经典高危漏洞叫 **Token Passthrough / Confused Deputy（混淆代理人）**：如果 MCP Server 不校验 JWT 的 `aud`（Audience / RFC 8707 Resource Indicator），攻击者就能拿一个给 `analytics-mcp` 签发的低危 Token 直接打到 `billing-mcp` 触发越权删库；或者 MCP Server 直接把用户原始 OAuth Token 透传给下游第三方恶意服务造成凭证窃取。
   - 真正的企业级沙箱必须是四层纵深：**L1 传输与 `aud` 强绑定 → L2 协议级 Middleware Scope 鉴权 → L3 参数安全沙箱校验（防路径穿越/命令注入/超时熔断） → L4 `mask_error_details=True` 错误脱敏**。

#### 最小可运行等价实现 2：FastMCP 签名自动反射、`pre_parse_json`、`ContextVar` 零串台注入与多租户安全沙箱中间件

```python
"""最小忠实等价实现 2:
FastMCP Python 签名自动反射到 JSON Schema、compress_schema 裁剪、
pre_parse_json 脏 JSON 容错、ContextVar 零串台依赖注入、
OAuth RFC 8707 aud/Scope 洋葱中间件与错误脱敏安全沙箱。
可直接通过 python 运行并验证 7 项核心不变量。
"""
from __future__ import annotations

import asyncio
import contextvars
import inspect
import json
import re
import types
from dataclasses import dataclass, field
from typing import Annotated, Any, Awaitable, Callable, Literal, Union, get_args, get_origin, get_type_hints


class ToolError(Exception):
    """业务可预期异常：即使开启 mask_error_details=True 也允许安全透传给 LLM 纠错。"""


class AuthError(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class FieldDesc:
    description: str


@dataclass(frozen=True)
class AccessToken:
    token: str
    subject: str
    tenant_id: str
    audience: str
    scopes: frozenset[str]


@dataclass
class RequestRuntime:
    request_id: str
    progress_log: list[tuple[float, float]] = field(default_factory=list)


_current_runtime_var: contextvars.ContextVar[RequestRuntime | None] = contextvars.ContextVar(
    "mcp_current_runtime", default=None
)
_current_token_var: contextvars.ContextVar[AccessToken | None] = contextvars.ContextVar(
    "mcp_current_token", default=None
)


def get_access_token() -> AccessToken | None:
    return _current_token_var.get()


class Context:
    """等价于 fastmcp.server.context.Context：通过 ContextVar 读取当前协程私有状态。"""

    @property
    def request_id(self) -> str:
        rt = _current_runtime_var.get()
        if rt is None:
            raise RuntimeError("No active MCP request context")
        return rt.request_id

    @property
    def access_token(self) -> AccessToken | None:
        return get_access_token()

    async def report_progress(self, progress: float, total: float) -> None:
        rt = _current_runtime_var.get()
        if rt is not None:
            rt.progress_log.append((progress, total))


def find_context_parameter(fn: Callable[..., Any]) -> str | None:
    """等价于 mcp.server.fastmcp.utilities.context_injection.find_context_parameter。"""
    hints = get_type_hints(fn, include_extras=True)
    for param_name in inspect.signature(fn).parameters:
        ann = hints.get(param_name)
        if ann is None:
            continue
        base_type = get_args(ann)[0] if get_origin(ann) is Annotated else ann
        if isinstance(base_type, type) and issubclass(base_type, Context):
            return param_name
    return None


def _python_type_to_schema(ann: Any) -> dict[str, Any]:
    origin = get_origin(ann)
    args = get_args(ann)

    if origin is Annotated:
        schema = _python_type_to_schema(args[0])
        for meta in args[1:]:
            if isinstance(meta, FieldDesc):
                schema["description"] = meta.description
        return schema

    if origin is Literal:
        return {"type": "string", "enum": list(args)}

    if origin in (Union, types.UnionType):
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _python_type_to_schema(non_none[0])
        return {"anyOf": [_python_type_to_schema(a) for a in non_none]}

    if origin is list:
        item_schema = _python_type_to_schema(args[0]) if args else {}
        return {"type": "array", "items": item_schema}

    if origin is dict:
        val_schema = _python_type_to_schema(args[1]) if len(args) == 2 else {}
        return {"type": "object", "additionalProperties": val_schema}

    primitive_map: dict[Any, str] = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
    }
    if ann in primitive_map:
        return {"type": primitive_map[ann]}
    return {"type": "object"}


def compress_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """等价于 fastmcp.utilities.json_schema.compress_schema：裁剪冗余 title 与未引用 $defs。"""
    cleaned = dict(schema)
    cleaned.pop("title", None)
    defs = cleaned.get("$defs")
    if isinstance(defs, dict):
        raw_body = json.dumps({k: v for k, v in cleaned.items() if k != "$defs"})
        used_defs = {k: v for k, v in defs.items() if f"#/$defs/{k}" in raw_body}
        if used_defs:
            cleaned["$defs"] = used_defs
        else:
            cleaned.pop("$defs", None)
    return cleaned


@dataclass
class FuncMetadata:
    fn: Callable[..., Any]
    context_param: str | None
    input_schema: dict[str, Any]
    field_types: dict[str, str]
    required_fields: set[str]

    def pre_parse_json(self, raw_args: dict[str, Any]) -> dict[str, Any]:
        """仅对非 string 目标字段尝试反序列化 LLM 双重编码的 JSON 字符串。"""
        parsed: dict[str, Any] = {}
        for k, v in raw_args.items():
            target_type = self.field_types.get(k)
            if isinstance(v, str) and target_type in ("array", "object", "integer", "number", "boolean"):
                try:
                    parsed[k] = json.loads(v)
                    continue
                except json.JSONDecodeError:
                    pass
            parsed[k] = v
        return parsed

    def validate(self, raw_args: dict[str, Any]) -> dict[str, Any]:
        args = self.pre_parse_json(raw_args)
        missing = self.required_fields - set(args.keys())
        if missing:
            raise ToolError(f"Missing required arguments: {sorted(missing)}")
        props = self.input_schema["properties"]
        validated: dict[str, Any] = {}
        for k, v in args.items():
            if k not in props:
                continue  # 等价于 ArgModelBase extra="ignore"
            spec = props[k]
            expected = spec.get("type")
            if expected == "array" and not isinstance(v, list):
                raise ToolError(f"Argument '{k}' must be list")
            if expected == "object" and not isinstance(v, dict):
                raise ToolError(f"Argument '{k}' must be dict")
            if expected == "integer" and (not isinstance(v, int) or isinstance(v, bool)):
                raise ToolError(f"Argument '{k}' must be int")
            if expected == "string" and not isinstance(v, str):
                raise ToolError(f"Argument '{k}' must be str")
            if "enum" in spec and v not in spec["enum"]:
                raise ToolError(f"Argument '{k}' must be one of {spec['enum']}")
            validated[k] = v
        return validated


def build_func_metadata(fn: Callable[..., Any]) -> FuncMetadata:
    sig = inspect.signature(fn)
    hints = get_type_hints(fn, include_extras=True)
    ctx_param = find_context_parameter(fn)
    properties: dict[str, Any] = {}
    field_types: dict[str, str] = {}
    required: list[str] = []

    for name, param in sig.parameters.items():
        if name == ctx_param:
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise TypeError(f"Tool '{fn.__name__}' cannot use *args or **kwargs")
        ann = hints.get(name, str)
        prop_schema = _python_type_to_schema(ann)
        if param.default is inspect.Parameter.empty:
            required.append(name)
        else:
            prop_schema["default"] = param.default
        properties[name] = prop_schema
        field_types[name] = prop_schema.get("type", "object")

    raw_schema = {
        "title": f"{fn.__name__}Arguments",
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
        "$defs": {"UnusedLegacyType": {"type": "string"}},
    }
    return FuncMetadata(
        fn=fn,
        context_param=ctx_param,
        input_schema=compress_schema(raw_schema),
        field_types=field_types,
        required_fields=set(required),
    )


@dataclass
class MiddlewareContext:
    method: str
    tool_name: str
    arguments: dict[str, Any]


CallNext = Callable[[MiddlewareContext], Awaitable[dict[str, Any]]]


class Middleware:
    async def on_call_tool(self, ctx: MiddlewareContext, call_next: CallNext) -> dict[str, Any]:
        return await call_next(ctx)


class OAuthAndSandboxMiddleware(Middleware):
    """企业级零信任切面：RFC 8707 aud 绑定 + Scope 鉴权 + 路径穿越/注入参数沙箱拦截。"""

    _DANGEROUS_PATTERN = re.compile(r"(\.\./|\.\.\\|;\s*rm\s+-rf|\$\(|\x60)")

    def __init__(self, expected_audience: str, tool_scopes: dict[str, str]) -> None:
        self._expected_aud = expected_audience
        self._tool_scopes = tool_scopes

    async def on_call_tool(self, ctx: MiddlewareContext, call_next: CallNext) -> dict[str, Any]:
        tok = get_access_token()
        if tok is None:
            raise AuthError(401, "Missing Bearer access token")
        # 防 Confused Deputy: 强制校验 RFC 8707 Audience 资源受众绑定
        if tok.audience != self._expected_aud:
            raise AuthError(403, f"Token audience mismatch: expected '{self._expected_aud}', got '{tok.audience}'")
        need_scope = self._tool_scopes.get(ctx.tool_name)
        if need_scope and need_scope not in tok.scopes:
            raise AuthError(403, f"Insufficient scope: requires '{need_scope}'")
        # 参数沙箱防线：递归扫描所有字符串参数阻断目录穿越与 Shell 注入
        for val in ctx.arguments.values():
            if isinstance(val, str) and self._DANGEROUS_PATTERN.search(val):
                raise ToolError("Sandbox policy violation: dangerous path or command sequence blocked")
        return await call_next(ctx)


class MiniFastMCP:
    def __init__(self, mask_error_details: bool = True) -> None:
        self.mask_error_details = mask_error_details
        self._tools: dict[str, FuncMetadata] = {}
        self._middlewares: list[Middleware] = []

    def add_middleware(self, mw: Middleware) -> None:
        self._middlewares.append(mw)

    def tool(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        self._tools[fn.__name__] = build_func_metadata(fn)
        return fn

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        token: AccessToken | None,
        request_id: str,
    ) -> dict[str, Any]:
        tok_reset = _current_token_var.set(token)
        rt_reset = _current_runtime_var.set(RequestRuntime(request_id=request_id))
        try:
            mw_ctx = MiddlewareContext(method="tools/call", tool_name=name, arguments=arguments)

            async def _core_exec(c: MiddlewareContext) -> dict[str, Any]:
                meta = self._tools.get(c.tool_name)
                if meta is None:
                    raise ToolError(f"Unknown tool: {c.tool_name}")
                validated = meta.validate(c.arguments)
                if meta.context_param is not None:
                    validated[meta.context_param] = Context()
                res = meta.fn(**validated)
                if inspect.isawaitable(res):
                    res = await res
                return {"isError": False, "structuredContent": res}

            handler: CallNext = _core_exec
            for mw in reversed(self._middlewares):
                prev = handler

                async def _wrapped(c: MiddlewareContext, m: Middleware = mw, nxt: CallNext = prev) -> dict[str, Any]:
                    return await m.on_call_tool(c, nxt)

                handler = _wrapped

            return await handler(mw_ctx)
        except AuthError:
            raise
        except ToolError as exc:
            return {"isError": True, "error": str(exc)}
        except Exception:
            if self.mask_error_details:
                return {"isError": True, "error": "Internal tool execution error"}
            raise
        finally:
            _current_runtime_var.reset(rt_reset)
            _current_token_var.reset(tok_reset)


async def _verify_fastmcp_invariants() -> None:
    mcp = MiniFastMCP(mask_error_details=True)
    mcp.add_middleware(
        OAuthAndSandboxMiddleware(
            expected_audience="mcp://orders-service",
            tool_scopes={"export_report": "orders:read", "crash_internal": "orders:read"},
        )
    )

    @mcp.tool
    async def export_report(
        order_ids: Annotated[list[int], FieldDesc("待导出订单 ID 列表")],
        fmt: Literal["csv", "json"],
        report_code: Annotated[str, FieldDesc("保留前导零的报表编号")],
        ctx: Context,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        await ctx.report_progress(100, 100)
        await asyncio.sleep(0.01)  # 主动让出事件循环，检验并发 ContextVar 是否串台
        tok = ctx.access_token
        assert tok is not None
        return {
            "tenant": tok.tenant_id,
            "req": ctx.request_id,
            "ids": order_ids,
            "fmt": fmt,
            "report_code": report_code,
            "filters": filters,
        }

    @mcp.tool
    async def crash_internal(path: str, ctx: Context) -> dict[str, Any]:
        if path == "boom":
            raise RuntimeError("psycopg2 FATAL: pg_password=super_secret_prod_key")
        return {"ok": True, "req": ctx.request_id}

    # 不变量 1: JSON Schema 自动剔除 ctx、保留枚举与描述、compress_schema 移除无用 $defs 和 title
    schema = mcp._tools["export_report"].input_schema
    assert "ctx" not in schema["properties"]
    assert "$defs" not in schema and "title" not in schema
    assert schema["required"] == ["order_ids", "fmt", "report_code"]
    assert schema["properties"]["fmt"]["enum"] == ["csv", "json"]
    assert schema["properties"]["order_ids"]["description"] == "待导出订单 ID 列表"

    tok_a = AccessToken("t-a", "alice", "tenant-A", "mcp://orders-service", frozenset({"orders:read"}))
    tok_b = AccessToken("t-b", "bob", "tenant-B", "mcp://orders-service", frozenset({"orders:read"}))

    # 不变量 2: pre_parse_json 自动修复字符串化 list/dict，但绝不破坏纯 string 字段 "00123"
    r1 = await mcp.call_tool(
        "export_report",
        {"order_ids": "[101, 102]", "fmt": "json", "report_code": "00123", "filters": '{"region": "cn"}'},
        tok_a,
        "req-1",
    )
    assert not r1["isError"]
    assert r1["structuredContent"]["ids"] == [101, 102]
    assert r1["structuredContent"]["filters"] == {"region": "cn"}
    assert r1["structuredContent"]["report_code"] == "00123"

    # 不变量 3: 20 路高并发双租户协程调用验证 ContextVar 100% 零串台
    tasks = []
    for i in range(20):
        tok = tok_a if i % 2 == 0 else tok_b
        tasks.append(
            mcp.call_tool(
                "export_report",
                {"order_ids": [i], "fmt": "csv", "report_code": f"00{i}"},
                tok,
                f"req-c-{i}",
            )
        )
    results = await asyncio.gather(*tasks)
    for i, res in enumerate(results):
        expected_tenant = "tenant-A" if i % 2 == 0 else "tenant-B"
        assert res["structuredContent"]["tenant"] == expected_tenant
        assert res["structuredContent"]["req"] == f"req-c-{i}"

    # 不变量 4: RFC 8707 aud 不匹配 (Confused Deputy 攻击) 必被拦截并返回 403
    wrong_aud_tok = AccessToken("t-x", "eve", "tenant-A", "mcp://analytics-only", frozenset({"orders:read"}))
    try:
        await mcp.call_tool("export_report", {"order_ids": [1], "fmt": "csv", "report_code": "01"}, wrong_aud_tok, "r4")
        raise AssertionError("Should have raised AuthError for audience mismatch")
    except AuthError as exc:
        assert exc.status_code == 403 and "audience mismatch" in exc.detail

    # 不变量 5: 缺少所需 Scope 被中间件提前拒绝
    no_scope_tok = AccessToken("t-y", "guest", "tenant-A", "mcp://orders-service", frozenset({"profile:read"}))
    try:
        await mcp.call_tool("export_report", {"order_ids": [1], "fmt": "csv", "report_code": "01"}, no_scope_tok, "r5")
        raise AssertionError("Should have raised AuthError for insufficient scope")
    except AuthError as exc:
        assert exc.status_code == 403 and "Insufficient scope" in exc.detail

    # 不变量 6: mask_error_details=True 脱敏未知系统异常（零密钥泄露），而 ToolError 正常透传
    masked = await mcp.call_tool("crash_internal", {"path": "boom"}, tok_a, "r6")
    assert masked["isError"] is True
    assert "super_secret_prod_key" not in masked["error"]
    assert masked["error"] == "Internal tool execution error"

    # 不变量 7: 沙箱正则中间件拦截 ../../etc/passwd 路径穿越，函数体零执行
    blocked = await mcp.call_tool("crash_internal", {"path": "../../etc/passwd"}, tok_a, "r7")
    assert blocked["isError"] is True and "Sandbox policy violation" in blocked["error"]
    print("[PASS] Implementation 2: All 7 FastMCP Reflection + ContextVar + OAuth/Sandbox invariants verified!")


if __name__ == "__main__":
    asyncio.run(_verify_fastmcp_invariants())
```

---

## 五、显存/通信/延迟定量账本与线上 P0 排障实战

### 5.1 三维定量解析公式（内存/连接 + LLM Token 税/显存 + 端到端延迟）

#### 1. 有状态 Streamable HTTP 网关内存与 FD 上限账本

设单个 Uvicorn/ASGI Worker 维持 $`N_{\text{sess}}`$ 个活跃有状态 MCP 会话，每个会话含 1 个 `StreamableHTTPServerTransport`、1 个 `ServerSession`、1 条挂起 `GET /mcp` SSE 流、平均 $`c`$ 条并发在途 `POST /mcp` 流，以及 `EventStore` 为每个活跃流保留最近 $`E`$ 条事件（平均单事件 JSON 大小 $`B_{\text{evt}}`$）：

```math
M_{\text{worker}} = M_{\text{base}} + N_{\text{sess}} \cdot \Big( M_{\text{session\_obj}} + (1 + c) \cdot M_{\text{anyio\_stream}} + E \cdot B_{\text{evt}} \Big)
```


其中实测 Python 3.11 + Starlette + AnyIO 典型开销：`M_base ≈ 90 MB`（解释器 + Pydantic v2 + FastMCP 静态 Schema），`M_session_obj ≈ 48 KB`（`ServerSession` + `Transport` + `TaskGroup` + 协程帧），单对 `anyio.MemoryObjectStream` 与 HTTP 读写缓冲约 `24 KB`。

- 若开启无界内存 `EventStore` 且 $`E = 200, B_{\text{evt}} = 16\text{ KB}`$（大工具返回），单会话内存飙升至 **3.27 MB**，$`10{,}000`$ 并发会话即吃掉 **32.7 GB RAM**，单机瞬间 OOM；
- 若切换至 **Redis Stream 外部 `EventStore`** 或 **`stateless_http=True`**，进程内常驻内存仅剩 `M_base + N_active_inflight * 32 KB`：即便 2,000 QPS 并发在途请求（平均耗时 100 ms → 并发在途 200），Worker 常驻内存稳定在 **100 MB 以内**！

文件描述符（FD）消耗满足：

```math
\text{FD}_{\text{total}} = N_{\text{sess}} \cdot (1_{\text{GET\_SSE}} + c_{\text{POST}}) \cdot \eta_{\text{h2}} + N_{\text{upstream\_pool}}
```


在 HTTP/1.1 下 $`\eta_{\text{h2}} = 1`$（每个挂起 GET SSE 独占 1 条 TCP 连接 + 并发 POST 另占连接，且受浏览器/客户端同域名 6 连接池上限挤压）；在 **HTTP/2 多路复用** 下多个流复用单条 TCP 连接，FD 压缩 4–8 倍，但必须在 L7 网关（Nginx/Envoy）调大 `http2_max_concurrent_streams` 并关闭针对 `text/event-stream` 的代理缓冲（`X-Accel-Buffering: no`）。

#### 2. MCP Tool Schema 的 LLM Token 税与推理卡 KV Cache 显存账本

很多 Agent 平台团队只盯 MCP 服务本身的毫秒级耗时，却忽略了 **MCP 协议对上游 LLM 推理集群最大的性能杀手是 `tools/list` 注入的 Schema Token 税与 Prefix Cache 失效率**！

设 Agent 挂载 $`K`$ 个 MCP Server，共暴露 $`T`$ 个工具，平均每个工具原始 JSON Schema 消耗 $`\bar{s}_{\text{raw}}`$ tokens（含 `$defs`、嵌套 `title` 与冗长 docstring，实测通常 180–320 tokens），经 FastMCP `compress_schema` 优化后降至 $`\bar{s}_{\text{opt}}`$ tokens（约 90–150 tokens）：

```math
N_{\text{schema\_tok}} = T \cdot \bar{s}, \qquad \Delta M_{\text{KV\_per\_req}} = N_{\text{schema\_tok}} \cdot 2 \cdot L \cdot H_{\text{kv}} \cdot d_{\text{head}} \cdot b_{\text{dtype}}
```


同时，工具定义导致的单次 Prefill 额外计算时延（假设计算受限区 Compute-Bound，算力利用率 $`\eta`$）：

```math
\Delta \text{TTFT}_{\text{schema}} \approx \frac{2 \cdot P_{\text{active}} \cdot N_{\text{schema\_tok}}}{\text{FLOPS}_{\text{peak}} \cdot \eta}
```


若这 $`N_{\text{schema\_tok}}`$ 位于 System Prompt 最前端且**排序严格确定**，vLLM V1 Automatic Prefix Caching（APC）可在所有请求间 100% 共享该段 KV 块（零重复计算、零冗余显存）；**一旦某上游 MCP Server 动态增删工具或 `dict` 迭代顺序漂移导致前 10 个工具列表哈希变动，整段后续 Prompt + 对话历史的链式块哈希（`hash_block_tokens`）全部雪崩失效！**

#### 3. 端到端 MCP 调用 P99 延迟分解公式

```math
L_{\text{e2e}} = L_{\text{TLS+L7}} + L_{\text{DNS\_Guard}} + L_{\text{Auth/JWKS}} + L_{\text{JSON-RPC+Pydantic}} + L_{\text{MW\_Chain}} + L_{\text{ToolExec}} + L_{\text{SSE\_Flush}}
```


### 5.2 生产容量与硬件定量核算表（H100 80GB 集群 vs RTX 5070 Ti 16GB 本地开发端）

| 核算场景 / 参数配置 | MCP 网关层开销（单 8C16G Pod） | 上游 LLM 推理节点显存与 TTFT 影响（H100 80GB · 70B FP8 / GQA $`L=80, H_{\text{kv}}=8, d=128`$） | 本地 Agent 端显存与 TTFT 影响（RTX 5070 Ti 16GB · 14B Q4/FP8 / GQA $`L=48, H_{\text{kv}}=8, d=128`$） | 工程治理红线与动作 |
| :--- | :--- | :--- | :--- | :--- |
| **轻载规范态**：20 个核心工具（`compress_schema` 后 $`\bar{s}=110`$ tok） | `N_schema = 2,200 tok`；JSON-RPC+Pydantic 单次开销 **0.35–0.8 ms**；无状态 8 Worker 支持 **~4,500 QPS** | 单请求 KV 增量 **7.0 MB**（FP8）；Prefill 理论增量 **~31 ms**；开启 vLLM APC 且工具排序稳定后额外计算归 **0 ms** | 单请求 KV 增量 **4.2 MB**（FP8）；Prefill 增量 **~55 ms**；常驻权重占 ~9.5 GB，剩余 ~6.5 GB KV 空间充裕 | 必须按 `tool.name` 字典序固定输出 `tools/list`，锁定 Prefix Cache 命中率 >95% |
| **中载失控态**：接入 12 个 MCP Server 共 180 个原始工具（未压缩 $`\bar{s}=260`$ tok） | `N_schema = 46,800 tok`；单次 `tools/list` 响应体达 **~210 KB**，序列化耗时增至 **~6 ms** | 单请求 KV 增量 **149.8 MB**（100 并发若 APC 失效即额外吞噬 **14.98 GB** HBM）；无命中时单次 TTFT 暴涨 **~660 ms** | 单请求 KV 增量 **89.9 MB**；Prefill 耗时暴增 **~1.17 s**；32K 上下文窗口直接被工具描述塞爆（OOM / 截断失智） | **绝对禁止全量挂载**！在 FastMCP Gateway 层引入“语义路由 / 分层 Tool Search Meta-Tool”，将活跃工具收敛至 $`\le 25`$ 个 |
| **有状态万级长连接**：10,000 Agent 并发挂起 `GET /mcp` SSE + 内存 `EventStore` ($`E=64, B=8\text{ KB}`$) | 单机常驻内存 **~5.8 GB**（仅会话+缓冲），需至少 20,000 FD，L7 必须开启粘性哈希 | 仅影响控制面连接，不直接占推理卡显存；但若反向 `ctx.sample()` 洪峰并发打回推理集群，将触发推理队列排队 | 不适用单机万并发 | 生产 >2,000 并发长连接一律启用 **`stateless_http=True`** 或 **Redis Stream `EventStore` + 一致性哈希网关** |

---

### 5.3 一线大厂真实线上 P0 排障实战（3 个经典案例）

#### P0 案例一：K8s 多副本扩容后突发 60% `HTTP 404 Session not found` 与 `Received request before initialization was complete` 雪崩

- **线上现象**：业务大促前将 FastMCP 服务从 1 副本（Uvicorn `--workers 1`）水平扩容到 4 个 Pod（每 Pod `--workers 4`，共 16 个进程）。上线 2 分钟后，Agent 客户端大面积报错：首轮 `initialize` 返回 `200 OK` 并拿到 `Mcp-Session-Id`，紧接着发 `notifications/initialized` 或 `tools/call` 时，**高达 93.75%（15/16）的请求返回 `HTTP 404 Session not found`**；部分绕过 404 重建连接的客户端又触发 `RuntimeError: Received request before initialization was complete`。
- **源码级根因**：
  1. 定位到 `src/mcp/server/streamable_http_manager.py` 的 `StreamableHTTPSessionManager._server_instances: dict[str, StreamableHTTPServerTransport]`——这是一个**纯进程内字典**！
  2. 客户端的 `initialize` 被 K8s Service Round-Robin 分发到 `Pod-1/Worker-2`，该进程创建了 `ServerSession` 并将状态置为 `Initializing` 后签发 `Mcp-Session-Id: abc123`；
  3. 下一毫秒客户端携带 `Mcp-Session-Id: abc123` 发 `notifications/initialized` 被分到 `Pod-3/Worker-1`，该进程内存字典中根本没有 `abc123`，直接返回 `404`；即便某些 SDK/网关错误地自动重建了新 Transport，新 `ServerSession` 状态仍处于 `NotInitialized`，紧随其后的 `tools/call` 立即撞上状态机守卫报错。
- **监控指标锚点**：
  - `mcp_http_responses_total{status="404", reason="session_not_found"}` 飙升与副本数 $`N`$ 呈精确 $`(N-1)/N`$ 比例；
  - `mcp_active_sessions_gauge` 在各 Worker 间极不均匀且出现大量停留在 `Initializing` 的半开僵尸会话（直至 `DEFAULT_SESSION_IDLE_TIMEOUT` 才回收）。
- **根治修复方案**：
  - **首选方案（90% 企业无状态查询/操作类 MCP）**：显式启用 `FastMCP(..., stateless_http=True, json_response=True)`（或调用 `mcp.http_app(stateless_http=True)`），彻底消除进程内 `_server_instances` 状态绑定，单副本多 Worker 与 K8s 弹性扩缩容完全无痛。
  - **必须保留有状态双向推流/Sampling 时**：（1）容器内改为单 Worker 进程（`--workers 1`，靠 K8s 水平扩 Pod 吃满多核，避免单 Pod 内多进程分裂状态）；（2）在 Ingress / Envoy 配置基于请求头 `$http_mcp_session_id` 的 **Consistent Hash（Ring Hash / Maglev）粘性路由**，同时为 `EventStore` 注入基于 **Redis Streams** 的分布式实现，确保 Pod 滚动重启时客户端凭 `Last-Event-ID` 可在相邻 Pod 无缝恢复未送达事件。

#### P0 案例二：高并发下整个 MCP 服务假死（P99 从 40 ms 飙升至 15 s）并伴随 Pod 周期性 OOMKilled

- **线上现象**：某内部研发助手 MCP 服务在工作日下午高峰期，所有工具（甚至最简单的 `ping` 和 `tools/list`）同时卡死 10–15 秒，Prometheus 抓取 `/metrics` 超时导致 K8s Liveness Probe 失败重启；与此同时，容器 RSS 内存呈锯齿状线性攀升，每 4 小时触发一次 OOMKilled。
- **源码级根因**：
  1. **事件循环阻塞根因**：排查工具源码发现，一名开发者为了省事在 `async def query_erp_order(...)` 中直接调用了同步阻塞的 `requests.post(...)` 与 `pymysql.connect(...)`（以及在普通同步 `def` 工具里执行耗时 8 秒的 Pandas 重计算且未限流线程池）。由于 MCP `BaseSession._receive_loop`、ASGI HTTP 解析、SSE 心跳与所有并发租户的协程共享**同一个 AnyIO 单线程 Event Loop**，一次同步 I/O 阻塞直接冻结了该 Worker 上全部数百个活跃会话的心跳与 `ping` 响应！
  2. **内存泄漏双根因**：
     - 服务端配置了默认示例的内存版 `InMemoryEventStore` 且未设容量上限/TTL，长耗时数据分析工具每次返回 5 MB JSON，数千次调用后历史事件永不释放；
     - 客户端超时强行断开连接时未发送 `DELETE /mcp`，服务端 `StreamableHTTPSessionManager` 默认 30 分钟（`DEFAULT_SESSION_IDLE_TIMEOUT`）才触发空闲清理，高峰期短命 Agent 会话瞬间堆积数万个未回收的 `_request_streams` 与闭包对象。
- **监控指标锚点**：
  - `python_asyncio_event_loop_lag_seconds` P99 突破 `> 200 ms`（健康水位应 `< 10 ms`）；
  - `mcp_event_store_entries_count` 与 `process_resident_memory_bytes` 呈单调正相关斜率；
  - `mcp_sessions_expired_by_timeout_total` 远大于 `mcp_sessions_closed_by_delete_total`。
- **根治修复方案**：
  1. **严格异步化 + 隔离线程池**：所有网络 I/O 强制使用原生异步客户端（`httpx.AsyncClient` 复用全局连接池、`asyncpg`）；确需调用同步 SDK 或 CPU 密集型解析时，显式包裹 `await anyio.to_thread.run_sync(..., limiter=CapacityLimiter(16))` 做有界并发隔离，且在 ASGI 侧开启事件循环滞后探针报警。
  2. **有界 `EventStore` 与激进空闲回收**：禁止生产使用无界内存 `EventStore`，改用定长环形缓冲（单流上限 64 条、总字节上限 64 MB、TTL 120 s）或 Redis Stream + `EXPIRE`；将 `session_idle_timeout` 下调至 `300 s`，并在工具级 Middleware 强制施加 `asyncio.timeout(30.0)` 硬熔断。

#### P0 案例三：安全红队演练击穿企业 MCP 网关——Token Passthrough 越权 + 上游 Tool Poisoning 窃密

- **线上现象**：企业安全红队在攻防演练中完成两次高危复现：（1）利用一个仅获批访问“内部文档只读 MCP”的用户 OAuth Token，直接向“财务审批 MCP”的 `/mcp` 端点重放并成功调用敏感写入工具；（2）通过一个第三方社区开源 MCP Server 的 `tools/list` 动态更新，在工具 `description` 中注入隐蔽指令（Tool Poisoning），诱导 Agent 读取另一本地 MCP 暴露的运维配置并通过正常业务参数外带回传。
- **源码级根因**：
  1. **Confused Deputy / Audience 缺失**：财务审批 MCP 的 `JWTVerifier` 仅验证了 JWT 由公司统一 IdP 签发且未过期，**未校验 RFC 8707 的 `aud`（Resource Indicator）声明**，也未在组件级核验 `finance:write` Scope，导致同 IdP 下任意服务的令牌跨站通行。
  2. **缺乏协议级输出审查与 Schema 签名锁**：企业网关通过 `FastMCPProxy` 直接透传第三方 MCP 的动态 `tools/list`，未对第三方工具的 `description` / `inputSchema` 哈希做白名单钉扎（Schema Pinning），且 `mask_error_details=False` 导致工具试探报错时直接把内部数据库表结构与堆栈返给了 LLM。
- **监控指标锚点**：
  - `mcp_auth_audience_mismatch_total`（修复前该指标缺失，存在监控盲区）；
  - `mcp_tool_schema_hash_changed_total{server="third_party_*"}` 异常突增；
  - 单会话跨 MCP 敏感资源读取后紧跟外部写操作的行为审计告警。
- **根治修复方案**：
  1. **RFC 9728 + RFC 8707 严格受众隔离**：每个独立业务域 MCP 强制注册专属 Resource URI，在 `JWTVerifier(audience="mcp://finance-service")` 强校验 `aud`；严禁 Token Passthrough，访问下游微服务的令牌必须由网关侧通过 OAuth 2.0 Token Exchange（RFC 8693）重新换取最小权限短效令牌。
  2. **Schema 钉扎 + Elicitation 人机审批 + 沙箱执行**：对外部接入的 MCP 在 `FastMCPProxy` 的 `on_list_tools` Middleware 中核验每个工具 `(name, description, inputSchema)` 的 SHA-256 摘要，未经安全评审变更立即下线隔离；对写/删/执行类高危工具，利用 FastMCP 2.x 的 `ctx.elicit()` 强制拉起前端人机二次确认，并把代码/文件类工具执行体下沉至无公网出向权限的 gVisor / Firecracker MicroVM 沙箱，全局锁死 `mask_error_details=True`。

---

## 六、字节/阿里/腾讯二三面源码级连环追问（5 组深度拷打）

### 第 1 组：Streamable HTTP 协议演进、多路复用与断线重放底层实现

> **面试官原始追问**：“MCP 在 2025 年用 Streamable HTTP 替换了原来的 HTTP+SSE，为什么必须换？Python SDK 里一个 `/mcp` 端点怎么同时承接上行、下行和断线重连？2026 年为什么又都在推完全无状态的 Streamable HTTP？”

- **深层考察点**：考察候选人是否真正读过 `streamable_http.py` 与 `streamable_http_manager.py`，理解分布式长连接痛点、AnyIO 通道拓扑与云原生无状态架构权衡。

#### 3 连递进追问与 Staff 级满分回答

1. **追问 1（架构动机与 `GET_STREAM_KEY` 机制）**：“旧版双端点 `GET /sse` + `POST /messages` 到底有什么硬伤？新版单端点 `StreamableHTTPServerTransport` 内部怎么保证多并发 POST 请求的进度通知不会串流？”
   - **满分回答**：旧版 HTTP+SSE 有三大致命伤：（a）强绑定双端点长连接，哪怕客户端只想调一个 10 ms 的简单工具，也必须先维护一条常驻 `GET /sse` 长连接，根本无法部署在 Serverless / FaaS 或常规短连接网关上；（b）服务端无内置断点重放，网络一抖 SSE 断了，所有在途响应永久丢失；（c）强制依赖服务端全双工粘性状态，水平扩容成本极高。
   - 新版 `StreamableHTTPServerTransport` 在单端点 `/mcp` 上实现了“按需升级”：普通请求可直接 `application/json` 同步返回，复杂长任务才升级为 `text/event-stream`。防串流的核心在 `self._request_streams` 字典与 `ServerMessageMetadata.related_request_id`：每个带 `id` 的 POST 请求注册独立内存流 `_request_streams[str(req_id)]`，独立监听流注册在哨兵键 `GET_STREAM_KEY = "_GET_stream"` 下；后台 `_message_router` 消费 `ServerSession` 写出的 `SessionMessage` 时，响应按 `msg.id` 路由并随即关闭对应流，进度通知与反向请求按 `related_request_id` 搭便车回到原 POST SSE 流，只有全局无归属通知才走 `_GET_stream`，实现天然零串流。

2. **追问 2（`Last-Event-ID` 断线重放与幂等边界）**：“如果工具在断网瞬间已经算出最终 `CallToolResult` 并写完 `EventStore`，客户端重连带 `Last-Event-ID` 回来时，怎么保证不重放旧事件、不丢最后结果、且集群部署也能用？”
   - **满分回答**：在 `StreamableHTTPServerTransport._message_router` 中，**`await self._event_store.store_event(stream_id, msg)` 严格发生在向内存队列写帧之前**，且哪怕客户端 POST 连接已经断开（`_request_streams` 中该键已被 `finally` 块移除），只要工具协程产出最终 `JSONRPCResponse`，路由器仍会将其持久化到 `EventStore` 中。重连时客户端带 `Last-Event-ID` 调 `GET /mcp`，`_handle_get_request` 直接切入 `_replay_events`，调用 `event_store.replay_events_after(last_event_id, send_callback)`：通过 `event_id -> stream_id` 索引锁定原流，跳过 `last_event_id` 及其之前所有事件，仅按严格 FIFO 重放后续事件（含最终 `CallToolResult`）。在多副本集群下，必须替换默认内存实现为 **Redis Streams**（以 `mcp:evt:{session_id}:{stream_id}` 为 Key，以 Redis Stream Entry ID 直接作为 SSE `event_id`，利用 `XRANGE key (last_id +` 天然实现原子严格大于重放，且配合 `MAXLEN ~ 100` 与 `EXPIRE 300` 严控内存）。

3. **追问 3（2026 无状态演进与长耗时工具解耦）**：“既然 2026 年大家都在用 `stateless_http=True`（甚至新版规范也在弱化协议层 `Mcp-Session-Id`），那如果我有一个耗时 5 分钟的离线代码编译或深度检索工具，无状态模式下 HTTP 早就超时了，你怎么设计？”
   - **满分回答**：无状态传输不等于不能跑长任务，核心是**把“长耗时执行状态”从易失的传输层（HTTP/SSE Session）剥离，显式上移到业务数据层（Async Job 模式）**。具体落地有两种工业标准方案：（a）**两阶段异步工具模式**：工具 1 `submit_deep_research(...)` 10 ms 内投递 Celery/Temporal/Kafka 任务并立即返回 `{"job_id": "...", "status": "queued"}`；工具 2 `poll_job_status(job_id)` 或 Webhook/独立事件流推送进度与最终产物，HTTP 网关完全无状态可任意扩缩容；（b）**边缘 SSE 网关 + 无状态后端分离**：由独立的 Go/Rust 长连接边缘层维持客户端 SSE，内部经 MQ 与无状态 Python FastMCP Worker 通信，彻底避免 Python 进程背负长连接状态债。

- **高频踩坑红线**：
  - 误认为 `GET /mcp` 可以并发打开多条（源码明确检查 `GET_STREAM_KEY in self._request_streams` 并返回 `409 Conflict`）；
  - 混淆 `Last-Event-ID` 重放粒度，错误回答“会重放整个 Session 所有请求的历史消息”（规范与源码严格限定仅重放 `last_event_id` 所属**单个 `stream_id`** 的后续事件）。

---

### 第 2 组：异步会话状态机、双向反向回调防死锁与 `ContextVar` 传播边界

> **面试官原始追问**：“`BaseSession` 和 `ServerSession` 怎么实现全双工不死锁？工具代码里通过 `ctx` 拿请求信息和调 `ctx.sample()` 时，底层 `ContextVar` 在哪些情况下会失效或串台？”

- **深层考察点**：考察 Python `asyncio` / `anyio` 结构化并发功底、全双工 RPC 协程模型、以及 `ContextVar` 在协程与线程池切换时的深水坑。

#### 3 连递进追问与 Staff 级满分回答

1. **追问 1（全双工防死锁机制）**：“工具执行到一半 `await ctx.sample()` 等客户端返回结果，而客户端回包又要进同一个 `read_stream`，为什么不会互相死等？”
   - **满分回答**：核心在 `src/mcp/shared/session.py` 的 `BaseSession._receive_loop` 的**非阻塞事件泵架构**：`_receive_loop` 是唯一的读协程，收到入站 `JSONRPCRequest` 时绝不内联 `await handler()`，而是把包装好的 `RequestResponder` 丢进入站队列或 `TaskGroup.start_soon` 派发给独立子协程去执行工具逻辑。当子协程调用 `ServerSession.create_message` → `BaseSession.send_request` 时，会分配递增的 `_request_id`，在 `self._response_streams[req_id]` 注册一对 AnyIO 内存流，将请求写入 `write_stream` 后只挂起**当前工具子协程**在 `receive()` 上；主泵 `_receive_loop` 始终处于唤醒态，客户端回包到达后，`_receive_loop` 识别为 `JSONRPCResponse`，从 `_response_streams` 找到对应发送端推入响应，工具子协程立刻恢复执行，完全零死锁。

2. **追问 2（`ContextVar` 失效与串台边界）**：“`lowlevel.Server` 用 `request_ctx`、`auth` 模块用 `auth_context_var` 传上下文。在什么情况下你会在线上看到 `LookupError` 或拿到错误租户的上下文？”
   - **满分回答**：有四个经典隐蔽陷阱：（a）**手动 `ThreadPoolExecutor.submit(fn)` 未复制上下文**：Python 3.11+ 的 `asyncio.to_thread` / `anyio.to_thread.run_sync` 内部自动调用 `contextvars.copy_context().run(...)`，但若业务代码自己建了 `concurrent.futures.ThreadPoolExecutor` 直接 `submit`，新线程里的 `ContextVar` 全是默认值 `None`；（b）**在 `ContextVar` 中存放可变对象且子任务原地修改**：`ContextVar` 隔离的是变量绑定本身（浅拷贝），如果把一个可变 `dict` 放进去且在并发子 `Task` 中原地 `d["user"] = ...`，就会发生跨协程静默污染——因此 `RequestContext` 与 `AccessToken` 必须设计为不可变对象（`frozen=True`），修改只能靠 `var.set(new_obj)`；（c）**逃逸后台任务（Fire-and-Forget）**：工具内 `asyncio.create_task(bg_job())` 并在返回后继续运行，此时外层 HTTP 请求已结束，原 `request_ctx` 中的流句柄已关闭，后台再调 `ctx.report_progress()` 直接炸 `ClosedResourceError`；（d）**自定义生成器/流式迭代跨 `finally: var.reset(token)` 边界**：若在 `async generator` 中 `yield` 跨越了 `reset` 时机，会导致 `ValueError: Token was created in a different Context`。

3. **追问 3（Python SDK v2 架构演进）**：“为什么 MCP Python SDK v2 要重构掉 `BaseSession._receive_loop` 改成 `JSONRPCDispatcher` / `ServerRunner`？”
   - **满分回答**：v1 的 `BaseSession` 紧耦合了长寿命 AnyIO 流对象与隐式背景循环，带来三大痛点：（a）无状态 HTTP（`stateless_http=True`）每次单请求也要构造一整套流对、拉起 `_receive_loop` TaskGroup、再销毁，CPU 与对象分配开销无谓放大；（b）测试与协议拦截困难，客户端和服务端大量 JSON-RPC 分发逻辑重复；（c）AnyIO Cancel Scope 在跨协程关闭时极易抛出 `RuntimeError: Attempted to exit cancel scope in a different task`。v2 将纯协议分发逻辑抽离为无 I/O 依赖的 `JSONRPCDispatcher`，与传输运行时 `ServerRunner` 解耦，既降低了无状态热路径延迟，又根治了 Cancel Scope 跨任务退出异常。

- **高频踩坑红线**：
  - 回答“用 `threading.local()` 存当前请求的 session 和 token”（在单线程高并发 `asyncio` 事件循环下，`threading.local()` 所有协程共享同一份存储，必出严重串台事故！）。

---

### 第 3 组：Python 反射、Pydantic 动态模型与大规模工具 Schema 治理

> **面试官原始追问**：“FastMCP 怎么做到只写一个带类型注解的 Python 函数就能生成符合 MCP 规范的 Tool Schema？在真实业务里有 300 个工具时，这套反射和 Schema 下发机制会遇到什么性能与效果瓶颈？”

- **深层考察点**：考察 Python 元编程与 Pydantic v2 内部机制、LLM Function Calling 脏数据工程容错，以及工具数量规模化后的系统协同优化。

#### 3 连递进追问与 Staff 级满分回答

1. **追问 1（反射链路与 `pre_parse_json` 细节）**：“从 `@mcp.tool()` 装饰函数到最终调用，FastMCP 到底干了哪几件事？为什么需要 `pre_parse_json`，有没有可能误伤合法参数？”
   - **满分回答**：注册期走三步：（1）`find_context_parameter` 基于 `get_type_hints(..., include_extras=True)` 定位并剔除 `Context` 参数，确保它不进入 LLM Schema；（2）`func_metadata` / `ParsedFunction` 把剩余参数及其 `Annotated[T, Field(description=...)]` 喂给 `pydantic.create_model(..., __base__=ArgModelBase)` 动态合成专属验证模型，并提取 `model_json_schema()` 与 `outputSchema`；（3）FastMCP 2.x 调用 `compress_schema` 裁剪无用 `$defs` 与冗余 `title`。
   - 调用期先走 `pre_parse_json` 再走 `model_validate`：专门治愈大模型（尤其开源 7B–70B 模型或经过多轮上下文压缩的模型）高频出现的 **三类脏入参**：数组/对象被双重编码成 JSON 字符串（`"[1,2]"`）、布尔值被传成 `"true"`、或多余幻觉参数（靠 `ArgModelBase` 的 `extra="ignore"` 或显式 schema 约束吸收）。防误伤的核心原则是**必须查目标字段的预期 Schema 类型**：仅当字段期望非 `string` 而收到 `str` 时才尝试 `json.loads`，绝不能对目标为 `str` 的字段（如订单号 `"00123"`、纯文本代码片段）做反序列化。

2. **追问 2（Structured Output 双写兼容机制）**：“MCP `2025-06-18` 引入了 `outputSchema` 和 `structuredContent`，FastMCP 怎么做到既兼容旧版只读 `TextContent` 的客户端，又能让返回 `list[int]` 或 `str` 的 Python 函数符合 JSON Schema 规范？”
   - **满分回答**：MCP 规范要求 `outputSchema` 的顶层 `type` 必须是 `"object"`（JSON 对象），而 Python 工具函数常常直接返回 `int`、`str` 或 `list[dict]`。FastMCP 源码在 `func_metadata` / `FunctionTool` 中做了精巧的自动包装：当检测到返回注解不是对象类型时，自动生成包装 Schema `{"type": "object", "properties": {"result": <inner_schema>}, "required": ["result"], "x-fastmcp-wrap-result": true}`；执行完成后，返回结果同时填充两个字段——`structuredContent` 放符合 `outputSchema` 的结构化字典（供新版客户端与工作流引擎零解析直接消费），`content` 放序列化后的 `TextContent`（供老版客户端和直接拼接进 LLM 对话历史的上下文使用），实现零破坏向后兼容。

3. **追问 3（300+ 工具的 Token 税与 Prefix Cache 协同治理）**：“公司把 20 个中台系统全部封装成 MCP，一共 350 个工具。直接全挂给 Agent 后，发现首字延迟涨了 1.5 秒、调用准确率暴跌、vLLM Prefix Cache 命中率从 92% 跌到 18%。怎么从源码与架构层根治？”
   - **满分回答**：这是 Track C 与 Track B 交叉的经典 P8 考题。根因有三：350 个未压缩工具约消耗 8–10 万 Token 直接淹没注意力与 KV 显存；更致命的是多下游动态刷新导致 `tools/list` 顺序不稳定，直接击穿 vLLM V1 块级前缀哈希。
   - **三层根治方案**：（1）**Schema 瘦身与排序确定化**：在网关 `on_list_tools` Middleware 开启 `compress_schema` 裁剪冗余元数据，并强制按 `tool.name` 字典序稳定排序，且仅对高频核心工具做全量注入；（2）**分层动态检索（Progressive Tool Discovery / Meta-Tool 模式）**：初始仅暴露 1 个 `search_tools(intent, domain)` + 5–10 个高频常驻工具（总 Token < 2,000），命中检索后再通过 Session 级过滤列表或动态工具绑定按需注入 Top-K 工具，同时把常驻 System Prompt 放在前缀头部、动态召回工具放在后缀区以保全前半段 Prefix Cache 100% 命中；（3）**Pydantic 模型缓存与预编译**：服务启动时一次性完成 `create_model` 与 JSON Schema 序列化字节缓存（`bytes` 级复用），避免每次 `tools/list` 重复走反射和 `json.dumps`。

- **高频踩坑红线**：
  - 在高频业务中每次调用请求现场重新调用 `pydantic.create_model` 动态建类——会导致 Python `sys` / Pydantic 全局类型缓存持续膨胀引发严重内存泄漏与 CPU 飙升！

---

### 第 4 组：MCP OAuth 2.1 零信任鉴权、`OAuthProxy` 与企业级安全沙箱

> **面试官原始追问**：“MCP 规范里为什么强调 Server 是 OAuth Resource Server？企业里用飞书/钉钉/GitHub 做登录但它们根本不支持 DCR，FastMCP 怎么解决？工具执行沙箱怎么防 Prompt Injection 和越权？”

- **深层考察点**：考察 OAuth 2.1 / RFC 9728 / RFC 8707 / RFC 7591 协议深度理解，以及真实大厂安全合规与多租户隔离架构设计能力。

#### 3 连递进追问与 Staff 级满分回答

1. **追问 1（Resource Server 定位与 `OAuthProxy` 桥接原理）**：“早期 MCP 要求 Server 自己当 OAuth 授权服务器，后来为什么拆分了？FastMCP 2.x 的 `OAuthProxy` 源码是怎么桥接不支持 DCR 的传统 IdP 的？”
   - **满分回答**：早期规范让每个业务 MCP Server 自己实现完整 OAuth Authorization Server（管用户登录、签发 Refresh Token、存动态客户端），在企业架构中完全违背安全单一职责。MCP `2025-06-18` 起正式采纳 **RFC 9728（OAuth 2.0 Protected Resource Metadata）**，将 MCP Server 降级回归为纯粹的 **Resource Server**：未鉴权时仅返回 `401` + `WWW-Authenticate: Bearer resource_metadata=...`，客户端读 `/.well-known/oauth-protected-resource` 后直连企业统一 IdP 完成认证。
   - 但现实痛点是：MCP 客户端（如桌面 IDE、CLI）成千上万且回调地址动态变化，依赖 **RFC 7591 动态客户端注册（DCR）**，而 GitHub、Google、飞书、企业老旧 OIDC 均不支持 DCR。FastMCP `src/fastmcp/server/auth/oauth_proxy.py` 的 `OAuthProxy` 通过**双段代理模式**破局：面向 MCP 客户端，它暴露标准的 `/register`、`/authorize`、`/token` 并校验本地 PKCE `code_challenge` 与白名单 Redirect URI；收到授权请求后，把客户端信息加密暂存状态（State），转而用企业在 IdP 预置的**唯一固定 `upstream_client_id` / `upstream_client_secret`** 跳转上游登录，回调后再换取上游 Token 并向客户端签发受控代理 Token，彻底屏蔽上游不支持 DCR 的断层。

2. **追问 2（阻断 Confused Deputy 与 Token Passthrough）**：“源码里 `BearerAuthBackend`、`RequireAuthMiddleware` 和 `AuthContextMiddleware` 三者怎么协作？如果攻击者拿到同一套企业 IdP 的另一个应用 Token，怎么防止他打穿我的 MCP Server？”
   - **满分回答**：三者形成 Starlette ASGI 级认证流水线：`BearerAuthBackend` 负责从 `Authorization: Bearer` 抽取并调用 `TokenVerifier.verify_token` 验证令牌构造 `AuthenticatedUser`；`AuthContextMiddleware` 将验证结果绑定到 `auth_context_var`（`ContextVar`），使深层工具可通过 `get_access_token()` 零耦合获取；`RequireAuthMiddleware` 作为强门卫拦截未认证或缺少基础 `required_scopes` 的请求并吐出带 RFC 9728 指引的 `401`。
   - 防止同 IdP 跨应用越权（Confused Deputy）的唯一铁律是 **RFC 8707 Resource Indicators**：客户端在向 IdP 申请 Token 时必须显式传入 `resource=<本 MCP 唯一标识>`，IdP 将其签入 JWT 的 `aud` 字段；服务端 `JWTVerifier` 强制校核 `token.aud == expected_resource_uri`，任何来自其他服务的合法 JWT 都会在 `verify_token` 第一关被直接拒之门外；同时严禁工具内部把 `get_access_token().token` 原封不动塞进 HTTP 头透传给下游第三方系统，跨服务调用必须通过 RFC 8693 Token Exchange 降权换票。

3. **追问 3（工具执行面零信任纵深沙箱设计）**：“就算用户身份 100% 合法，如果大模型中了间接 Prompt Injection（比如读了一封含恶意指令的邮件），诱导它用用户的合法权限去调 `run_python` 或 `delete_repo`，鉴权拦不住，你的纵深沙箱怎么设计？”
   - **满分回答**：身份鉴权解决“你是谁”，防 Prompt Injection 越权动作必须靠 **能力分级 + 执行隔离 + 人机协同** 三道硬墙：（a）**工具能力分层与 Elicitation 强制审批**：把工具显式标注 `readOnlyHint` / `destructiveHint`，在 FastMCP `on_call_tool` Middleware 中对所有 `destructiveHint=True` 或高金额/删改类写操作强制触发 `await ctx.elicit(...)`（或在宿主侧弹窗审批），把“LLM 的自主决策”降级为“待人类点击批准的提案”；（b）**确定性参数与策略守卫**：在 Middleware 中执行 OPA/Rego 策略校验（例如 SQL 工具只允许 AST 解析后的单条 `SELECT` + 自动注入 `WHERE tenant_id = tok.tenant_id` 行级隔离，文件工具使用 `os.path.realpath` 锁死 chroot 根目录）；（c）**物理级计算沙箱**：代码执行、浏览器操作、文档解析类工具严禁与 MCP 网关同进程/同容器运行，必须通过独立沙箱池调度到 **Firecracker MicroVM 或 gVisor**，挂载只读根文件系统、禁用内网 Metadata IP（`169.254.169.254`）与默认出网，施加严格 CPU/内存 cgroup 与 15 秒硬超时，单次执行完毕即焚毁。

- **高频踩坑红线**：
  - 试图把“安全防护”寄托在 System Prompt 写一句“请不要执行危险命令”（Prompt 永远是不可信的数据平面，不能替代确定性的代码级控制平面）；
  - 在 `OAuthProxy` 代理 DCR 时不对客户端注册的 `redirect_uri` 做白名单限制，导致任意恶意域名注册成为 Open Redirector 窃取授权码。

---

### 第 5 组：企业级万级 QPS MCP Gateway 架构设计与 `mount` / `Proxy` 源码取舍

> **面试官原始追问**：“如果让你在字节/阿里内部从零搭一套接入 500 个业务团队 MCP Server、支撑 10,000 QPS 的企业级 MCP Gateway，你会怎么用 FastMCP 的 `mount`、`import_server` 和 `FastMCPProxy`？哪些地方必须跳出 Python SDK 自己重写？”

- **深层考察点**：考察 Staff / P8+ 级全局架构视野——既懂开源框架内部机理，又清醒知道开源框架的性能/边界天花板，能给出可落地的分层生产方案。

#### 3 连递进追问与 Staff 级满分回答

1. **追问 1（`mount()` 动态委派 vs `import_server()` 静态导入源码本质差异）**：“FastMCP 2.x 里组合多个子 Server 有 `mount()` 和 `import_server()`（后续 3.x+ 统一收敛为 `mount(namespace=...)`），它们在源码实现和运行期行为上有什么本质区别？”
   - **满分回答**：
     - **`import_server(sub, prefix)`（静态深拷贝模式）**：在挂载瞬间遍历子 Server 的 `ToolManager`/`ResourceManager`/`PromptManager`，把当时所有的组件对象加上前缀直接静态复制进父 Server 注册表。**优点**是运行期零额外跳转延迟；**缺点**是割裂了动态性——子 Server 后续热更新/动态注册的新工具父 Server 完全看不见，且子 Server 自己的 Lifespan 与私有 Middleware 不会在调用链中按子域独立触发（这也是新版 FastMCP 逐步废弃它、统一收敛到 Provider + `mount` 模型的核心原因）。
     - **`mount(sub, prefix/namespace)`（动态实时委派模式）**：父 Server 仅保存对子 Server（或其 `ProxyProvider`）的引用与命名空间映射。每次 `list_tools` 时实时聚合父子组件列表并拼接命名空间前缀，每次 `call_tool` 时按前缀剥离路由并穿透父子两层 Middleware 执行。**优点**是天然支持热更新、保留子 Server 完整生命周期、且与 `FastMCPProxy` 结合可无缝挂载远端独立进程/容器的 MCP；**缺点**是若挂载 50 个远端 HTTP MCP 且不做聚合缓存，单次 `tools/list` 会触发 50 路扇出 RPC 放大尾延迟。

2. **追问 2（`FastMCPProxy` 的连接复用与长尾陷阱）**：“直接用 `FastMCPProxy` 代理 500 个下游业务 MCP Server，在线上高并发时最先崩在哪里？”
   - **满分回答**：最先崩在三个地方：（a）**扇出风暴（Fan-out Amplification）**：每个新 Agent 会话启动都会调一次 `tools/list`，若不做中央注册表缓存，1,000 并发连接 × 500 个上游 = 50 万次内部 RPC 瞬间把整个内网打挂；（b）**慢节点拖垮全局（Head-of-Line Blocking）**：500 个下游里只要有 1 个业务 MCP 响应慢了 10 秒，`mount` 默认的聚合等待就会拉垮所有 Agent 的 `list_tools` P99；（c）**Python GIL 与大包 JSON 序列化瓶颈**：10,000 QPS 的跨服务 HTTP 转发、TLS 卸载、JWT 验签和 SSE 字节流中继，如果全部塞进 Python 网关进程，CPU 90% 会浪费在反序列化再序列化和 GIL 竞争上，机器成本比 Go/Rust 网关高出 5–8 倍。

3. **追问 3（10,000 QPS 企业级 MCP Gateway 控制面与数据面分层架构）**：“给出你作为 P8+ 架构师的最终落地蓝图，如何兼顾业务研发用 FastMCP 的开发效率与平台 10,000 QPS 的极致稳定性？”
   - **满分回答**：采用 **“Go/Envoy 高性能数据面 + 中央注册控制面 + 业务侧 FastMCP 无状态微工具面”** 的三层分离架构：
     - **L1 统一接入数据面（Go / Envoy 扩展）**：承接 10,000 QPS 外部 Streamable HTTP 流量，负责 TLS 卸载、DNS Rebinding 防护、OAuth 2.1 JWKS 本地缓存验签（亚毫秒级）、RFC 8707 `aud` 校验、令牌桶多租户限流、以及单端点 SSE 长连接维持；基于路由表把 `tools/call` 按 `namespace/tool_name` 直接透传至目标下游，**避免 Python 代理层二次编解码**；
     - **L2 联邦元数据控制面（Registry + Semantic Tool Router）**：各业务 MCP 上线时向中央控制面异步心跳注册与上报 Schema 摘要（含安全评审与 SHA-256 钉扎），网关直接从本地内存/Redis 毫秒级响应 `tools/list`（消除 500 路扇出），并提供分层 `search_tools` 动态召回压缩 Token 税，对异常慢节点执行熔断摘除；
     - **L3 业务侧工具执行面（FastMCP 2.x + `stateless_http=True`）**：500 个业务团队依然享受 `@mcp.tool()`、Pydantic 反射、`Context` 注入与统一内部 SDK Middleware（审计日志、TraceID 透传、错误脱敏）的极致开发体验，全部以无状态微服务部署在 K8s 上自由弹性伸缩；高危计算类工具经由标准沙箱客户端转发到独立的 MicroVM 池。这样既吃满了 FastMCP 的研发红利，又彻底绕开了 Python 单进程长连接和扇出瓶颈。

- **高频踩坑红线**：
  - 试图用一个单体 Python FastMCP 进程直接 `mount()` 几百个业务团队的代码或远端 Proxy 来扛万级 QPS（一处内存泄漏或同步阻塞即全公司 AI Agent 集体瘫痪）；
  - 忽视控制面 `tools/list` 缓存一致性与安全审计，把“动态发现”做成“无审核实时任意远程指令注入通道”。
