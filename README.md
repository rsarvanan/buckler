# Raven

A lightweight, composable Rust library for building LLM-powered agents. Write your agent logic once, run it against any provider.

## Features

- **Unified Provider Trait** — one async trait with `complete()` and `stream()` methods
- **Multi-Provider** — Anthropic, Ollama, and any OpenAI-compatible server (OpenAI, vLLM, llama.cpp)
- **Tool Registry** — define tools once, dispatch against any provider. Schema generation via schemars.
- **Agent Loop** — automatic tool call → execute → feed back → repeat cycle
- **Conversation Manager** — multi-turn history, token estimation, truncation, pluggable persistence
- **Streaming** — typed `StreamEvent` enum across all providers
- **Type Safe** — serde-based message types with tagged enum serialization

## Quick Start

```rust
use raven::*;

// Pick a provider
let provider = OpenAiProvider::new(
    Some("your-api-key".into()),
    Some("https://your-gateway.com/v1".into()),
    None,
);

// Register tools
let mut registry = ToolRegistry::new();
registry.register(Box::new(MyTool)).unwrap();

// Run the agent loop
let messages = vec![Message::user("What is 42 * 17?")];
let params = AgentLoopParams {
    model: "claude-opus-5-5".into(),
    system: Some("Use tools when appropriate.".into()),
    temperature: None,
    max_tokens: Some(4096),
    stop_sequences: None,
    max_iterations: Some(10),
};

let result = run_agent_loop(&provider, &registry, messages, params).await?;
```

## Examples

Run the interactive chat with a calculator tool:

```bash
OPENAI_BASE_URL=https://your-gateway/v1 \
OPENAI_API_KEY=your-key \
MODEL=claude-opus-5-5 \
cargo run --example chat
```

Or a one-shot query:

```bash
OPENAI_BASE_URL=https://your-gateway/v1 \
OPENAI_API_KEY=your-key \
MODEL=claude-opus-5-5 \
cargo run --example oneshot
```

**Supported provider configs:**

| Env vars | Provider |
|---|---|
| `OPENAI_BASE_URL` + `OPENAI_API_KEY` | Any OpenAI-compatible (vLLM, gateway) |
| `OPENAI_API_KEY` only | OpenAI |
| `OLLAMA_MODEL` | Ollama (local, no key) |
| `ANTHROPIC_API_KEY` | Anthropic |

## Defining Tools

```rust
use async_trait::async_trait;
use raven::*;

struct Calculator;

#[async_trait]
impl Tool for Calculator {
    fn name(&self) -> &str { "calculator" }
    fn description(&self) -> &str { "Add two numbers" }
    fn schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "a": { "type": "number" },
                "b": { "type": "number" }
            },
            "required": ["a", "b"]
        })
    }
    async fn call(&self, args: serde_json::Value) -> Result<String, ToolError> {
        let a = args["a"].as_f64().unwrap();
        let b = args["b"].as_f64().unwrap();
        Ok(format!("{}", a + b))
    }
}
```

## Architecture

```
raven
├── types          — Message, Content, CompletionRequest/Response
├── provider       — Provider trait, StreamEvent, ProviderError
├── providers
│   ├── anthropic      — Anthropic Messages API
│   ├── ollama         — Ollama via OpenAI-compat endpoint
│   ├── openai         — Any OpenAI-compatible API
│   └── openai_compat  — Shared wire format mapping
├── tool           — Tool trait, ToolRegistry
├── agent          — Agent loop (request → tool call → dispatch → repeat)
├── conversation   — Multi-turn history, token estimation, truncation
└── store          — Persistence trait, InMemoryStore
```

## Design Decisions

Architecture decisions are documented as ADRs in [`docs/adr/`](docs/adr/).

## Roadmap

- [x] Unified Provider Trait
- [x] Multi-Provider (Anthropic, Ollama, OpenAI-compat)
- [x] Tool Registry
- [x] Agent Loop
- [x] Conversation Manager
- [ ] Model Router — select provider per task
- [ ] Structured Output — typed extraction via serde/schemars
- [ ] Streaming Pipeline — composable middleware
- [ ] MCP Client — connect to external tool servers

## License

Apache 2.0
