# Raven

A lightweight, composable Rust library for building LLM-powered agents. Raven provides a unified interface across frontier APIs and open-weight model servers — write your agent logic once, run it against any provider.

## Features

- **Unified Provider Trait** — one async trait (`Provider`) with `complete()` and `stream()` methods
- **Multi-Provider** — Anthropic (Messages API), Ollama (local open-weight models), and any OpenAI-compatible server (OpenAI, vLLM, llama.cpp)
- **Streaming-First** — typed `StreamEvent` enum (TextDelta, ToolCallStart/Delta/End, Done) across all providers
- **Tool Support** — provider-agnostic tool call and tool result types
- **Type Safe** — serde-based message types with tagged enum serialization

## Quick Start

```rust
use raven::{Provider, CompletionRequest, Message};
use raven::providers::AnthropicProvider;

let provider = AnthropicProvider::new("your-api-key", None);
let request = CompletionRequest {
    model: "claude-sonnet-4-20250514".into(),
    messages: vec![Message::user("What is Rust?")],
    system: Some("Be concise.".into()),
    tools: vec![],
    temperature: None,
    max_tokens: Some(1024),
    stop_sequences: None,
};
let response = provider.complete(request).await?;
```

### Swap providers with one line

```rust
// Anthropic
let provider: Box<dyn Provider> = Box::new(AnthropicProvider::new("key", None));

// Ollama (local, no API key)
let provider: Box<dyn Provider> = Box::new(OllamaProvider::new(None, None));

// OpenAI / vLLM / llama.cpp
let provider: Box<dyn Provider> = Box::new(OpenAiProvider::new(Some("key"), None, None));
```

## Providers

| Provider | Backend | Auth | Streaming |
|---|---|---|---|
| `AnthropicProvider` | Anthropic Messages API | API key | SSE |
| `OllamaProvider` | Ollama (OpenAI-compat) | None (local) | SSE |
| `OpenAiProvider` | Any OpenAI-compatible API | Optional | SSE |

## Architecture

```
raven
├── types      — Message, Content, CompletionRequest/Response, ToolDefinition
├── provider   — Provider trait, StreamEvent, ProviderError, MockProvider
└── providers
    ├── anthropic      — Anthropic Messages API (reqwest)
    ├── ollama         — Ollama via OpenAI-compat endpoint
    ├── openai         — OpenAI-compatible APIs (async-openai)
    └── openai_compat  — Shared wire format mapping
```

## Design Decisions

Architecture decisions are documented as ADRs in [`docs/adr/`](docs/adr/):

- [ADR-00001](docs/adr/00001-core-message-types.md) — Core message types
- [ADR-00002](docs/adr/00002-provider-trait.md) — Provider trait
- [ADR-00003](docs/adr/00003-anthropic-provider.md) — Anthropic provider
- [ADR-00004](docs/adr/00004-ollama-provider.md) — Ollama provider
- [ADR-00005](docs/adr/00005-openai-compat-provider.md) — OpenAI-compatible provider

## Roadmap

- [ ] Tool Registry — define tools once, dispatch against any provider
- [ ] Conversation Manager — multi-turn history with persistence
- [ ] Model Router — select provider per task
- [ ] Structured Output — typed extraction via serde/schemars
- [ ] MCP Client — connect to external tool servers

## License

MIT
