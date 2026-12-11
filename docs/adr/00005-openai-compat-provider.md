---
id: ADR-00005
description: Implement the Provider trait for any OpenAI-compatible API (OpenAI, vLLM, llama.cpp) using async-openai with configurable base URL
authors: [rsarvanan]
superseded_by:
updated: 2026-12-11
tags: [openai, async-openai, vllm]
---
# OpenAI-Compatible Provider

#spec

## Problem
---
- Buckler has a Provider trait but no implementation for the most widely supported LLM API format. OpenAI's chat completions endpoint is the de-facto standard — vLLM, llama.cpp, and many other servers implement it. Without this provider, buckler cannot talk to the majority of LLM backends.

## Context
---
- Buckler is a Rust agent harness providing a unified interface across LLM providers.
- The Provider trait (ADR-00002) defines `complete()` and `stream()` methods. This task implements them for the OpenAI chat completions API.
- async-openai is a battle-tested Rust crate (2k+ stars) with built-in streaming, tool use, and configurable base URL. This provider is a thin adapter over it.
- Covers: OpenAI, vLLM, llama.cpp, and any server implementing `/v1/chat/completions`.

## Design Decisions
---
1. Use async-openai or build from scratch with reqwest?
	- async-openai. Handles HTTP, streaming, types, retries. No reason to rewrite.
	- Trade-off: dependency on a third-party crate. Acceptable — well-maintained and widely used.
2. How to handle configurable base URL?
	- async-openai's `OpenAIConfig` supports custom base URL. Pass it at construction.
	- Trade-off: none — built-in feature.
3. How to handle API key?
	- Required for OpenAI, optional for local servers (vLLM, llama.cpp). Constructor takes `Option<String>`.
	- Trade-off: no validation at construction. First call fails if key is missing for OpenAI.
4. How to map buckler types to async-openai types?
	- Dedicated mapping functions in the provider module. `From` trait impls where types align cleanly, manual mapping where they don't.
	- Trade-off: mapping code may drift if async-openai updates its types. Pin the dependency version.
5. How to test without hitting a real API?
	- wiremock for HTTP-level mocking. Mock the `/v1/chat/completions` endpoint.
	- Trade-off: adds a dev dependency. Standard approach for testing HTTP clients in Rust.

## Types
---
```rust
pub struct OpenAiProvider {
    client: async_openai::Client<OpenAIConfig>,
    default_model: Option<String>,
}

impl OpenAiProvider {
    pub fn new(api_key: Option<String>, base_url: Option<String>, default_model: Option<String>) -> Self;
}

#[async_trait]
impl Provider for OpenAiProvider {
    async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse, ProviderError>;
    fn stream(&self, request: CompletionRequest) -> BoxStream<'_, Result<StreamEvent, ProviderError>>;
}
```
- Request mapping: `CompletionRequest` → `CreateChatCompletionRequest`
- Response mapping: `CreateChatCompletionResponse` → `CompletionResponse`
- Stream mapping: async-openai `ChatCompletionResponseStream` → `BoxStream<StreamEvent>`
- Role mapping: buckler `Role` ↔ async-openai `Role`
- Content mapping: buckler `Content` → OpenAI messages (text as content, tool calls as `tool_calls` array)
- Tool mapping: buckler `ToolDefinition` → async-openai `ChatCompletionTool`

## Edge Cases
---
- Construction with no API key and no base URL uses OpenAI defaults (requires OPENAI_API_KEY env var)
- Construction with custom base URL and no API key works for local servers
- Empty messages list in CompletionRequest should forward to API and return whatever error the server gives
- Stream that encounters a network error mid-stream yields `Err(ProviderError::Http)` then ends
- Response with no choices returns `ProviderError::Api`
- Tool calls with empty arguments `{}` map correctly
- System prompt in `CompletionRequest.system` maps to a system message at the start of the messages array

## Acceptance Criteria
---
- [x] OpenAiProvider::new() constructs with optional API key, base URL, default model
- [x] complete() maps CompletionRequest to async-openai request and returns CompletionResponse
- [x] Response role, content, usage, and stop_reason map correctly
- [x] stream() returns a BoxStream yielding TextDelta and Done events
- [x] Tool definitions map from buckler ToolDefinition to async-openai ChatCompletionTool
- [x] Tool calls in response map to buckler Content::ToolCall
- [x] Custom base URL is used in requests
- [x] API errors map to ProviderError::Api
- [x] Connection errors map to ProviderError::Http or ProviderError::Other
- [x] System prompt maps to first message with system role
- [x] All types are Send + Sync

## Out of Scope
---
- OpenAI-specific features (assistants API, files API, image generation)
- Embeddings
- Direct vLLM/llama.cpp integration beyond the OpenAI-compat layer
- Retry logic (application concern)

## Assumptions
---
- async-openai handles connection pooling, TLS, and retries internally
- The OpenAI chat completions response format is stable across compatible servers
- Tool use follows the OpenAI function-calling format (`tool_calls` array in assistant messages)
