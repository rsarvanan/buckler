---
id: ADR-00003
description: Implement the Provider trait for Anthropic's Messages API with reqwest, mapping Anthropic's content block model and SSE streaming to buckler's unified types
authors: [rsarvanan]
superseded_by:
updated: 2026-12-11
tags: [anthropic, reqwest, sse]
---
# Anthropic Provider

#spec

## Problem
---
- Buckler has a Provider trait but no concrete implementation. Anthropic is the primary frontier API target. No official Rust SDK exists, so we must build a thin client from scratch.

## Context
---
- Anthropic Messages API uses a content-block array model — each message has `content: [{type, ...}]`, not a single string.
- System prompt is a separate top-level `system` field, matching buckler's `CompletionRequest.system`.
- Tool use is expressed as `tool_use` content blocks in assistant messages and `tool_result` blocks in user messages.
- SSE streaming uses event types: `message_start`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`.
- ADR-00001 defines buckler message types. ADR-00002 defines the Provider trait.

## Design Decisions
---
1. Use reqwest directly or a third-party Anthropic client?
	- reqwest directly. No official Rust SDK exists; community crates are fragmented and low-download.
	- Trade-off: must implement request/response serialization and SSE parsing ourselves.
2. How to parse SSE streams?
	- `reqwest-eventsource` crate. Purpose-built for SSE over reqwest.
	- Trade-off: adds a dependency. But hand-parsing SSE is error-prone.
3. How to handle Anthropic's content block model?
	- Map each Anthropic content block to a buckler `Content` variant: `text` → `Text`, `tool_use` → `ToolCall`, `tool_result` → `ToolResult`.
	- Trade-off: Anthropic puts `tool_result` in user messages; buckler's `Content::ToolResult` must be placed correctly during request mapping.
4. How to handle authentication?
	- `x-api-key` header on every request. Stored in config, never logged.
	- Trade-off: no token rotation. Acceptable for static API keys.
5. How to test without hitting the real API?
	- `wiremock` crate for HTTP-level mocking.
	- Trade-off: adds a dev dependency. Standard approach for Rust HTTP client testing.

## Types
---
```rust
pub struct AnthropicConfig {
    pub api_key: String,
    pub base_url: String,      // default: "https://api.anthropic.com"
    pub model: Option<String>, // default model if not in request
}

pub struct AnthropicProvider {
    config: AnthropicConfig,
    client: reqwest::Client,
}

impl AnthropicProvider {
    pub fn new(config: AnthropicConfig) -> Self;
}

// Implements Provider trait: complete() and stream()
```

**Anthropic wire format (request):**
```json
{
  "model": "claude-sonnet-4-5-20250514",
  "max_tokens": 1024,
  "system": "You are helpful.",
  "messages": [
    {"role": "user", "content": [{"type": "text", "text": "Hello"}]}
  ],
  "tools": [{"name": "...", "description": "...", "input_schema": {...}}]
}
```

**Anthropic wire format (response):**
```json
{
  "id": "msg_...",
  "type": "message",
  "role": "assistant",
  "content": [
    {"type": "text", "text": "Hello!"},
    {"type": "tool_use", "id": "toolu_...", "name": "search", "input": {"q": "rust"}}
  ],
  "model": "claude-sonnet-4-5-20250514",
  "stop_reason": "end_turn",
  "usage": {"input_tokens": 10, "output_tokens": 25}
}
```

## Edge Cases
---
- 4xx/5xx responses return `ProviderError::Api` with status code and error message from body
- Network failures (DNS, timeout) return `ProviderError::Http`
- Empty `tools` list omits the `tools` field from the wire request
- `CompletionRequest.system: None` omits the `system` field
- If the SSE stream is interrupted mid-response, yield `ProviderError::StreamClosed`
- If the response contains no content blocks, return an assistant message with empty content vec
- `tool_use` block `input` field maps to `Content::ToolCall.arguments`

## Acceptance Criteria
---
- [x] AnthropicProvider::new(config) creates a provider with API key, base URL, default model
- [x] complete() sends correct headers: x-api-key, anthropic-version, content-type
- [x] complete() maps CompletionRequest to Anthropic JSON body
- [x] complete() maps Anthropic response to CompletionResponse
- [x] complete() maps tool_use blocks to Content::ToolCall
- [x] Request maps Content::ToolResult to Anthropic tool_result in user messages
- [x] stream() sends request with stream: true
- [x] stream() yields TextDelta events from content_block_delta
- [x] stream() yields ToolCallStart/Delta/End from tool_use streaming
- [x] stream() yields Done with usage and stop_reason from message_delta
- [x] 4xx/5xx responses produce ProviderError::Api
- [x] All types are Send + Sync

## Out of Scope
---
- Batch API (Anthropic's async batch endpoint)
- Legacy completions API
- Embeddings (Anthropic does not offer an embeddings endpoint)
- Retry logic or rate limiting (application concern)

## Assumptions
---
- Anthropic API version `2023-06-01` is used for all requests
- `max_tokens` defaults to 4096 if not specified in CompletionRequest
- The `id` field in Anthropic responses is not stored in buckler types (not needed for the abstraction)
