---
id: ADR-00004
description: Implement the Provider trait for Ollama using its OpenAI-compatible endpoint, enabling local open-weight model usage with zero-config defaults
authors: [rsarvanan]
superseded_by:
updated: 2026-12-11
tags: [ollama, openai-compat, local]
---
# Ollama Provider

#spec

## Problem
---
- Buckler has a Provider trait but no implementation for local open-weight models. Without an Ollama provider, users cannot run agents against locally-hosted models like Llama, Mistral, or Phi.

## Context
---
- Ollama runs locally and exposes an OpenAI-compatible endpoint at `/v1/chat/completions`
- The wire format is identical to OpenAI's chat completions API, so mapping code is shared with the OpenAI-compat provider (task 005)
- No API key is required for local instances; optional for remote deployments
- This is one of the two primary providers (alongside Anthropic)

## Design Decisions
---
1. Use OpenAI-compatible endpoint or native Ollama API?
	- OpenAI-compatible endpoint. Same wire format as OpenAI — shared mapping module with task 005. Simpler, fewer dependencies.
	- Trade-off: loses Ollama-specific features (model management, native streaming format, embeddings). Acceptable — those are out of scope.
2. How to structure shared mapping code?
	- Extract into `src/providers/openai_compat.rs`. Both OllamaProvider and OpenAiProvider use it. Provider-specific code is config only.
	- Trade-off: coupling between providers through shared module. But the wire format is identical, so deduplication is correct.
3. How to handle no-auth local instances?
	- No API key by default. OllamaProvider takes an optional API key for remote Ollama deployments.
	- Trade-off: no auth validation at construction. First API call fails if the key is wrong on a remote instance.
4. How to test without a running Ollama instance?
	- `wiremock` for HTTP-level mocking. Test the full request/response cycle including serialization.
	- Trade-off: adds a dev dependency. Standard approach for HTTP client testing in Rust.

## Types
---
```rust
pub struct OllamaProvider {
    client: reqwest::Client,
    base_url: String,       // default: "http://localhost:11434"
    api_key: Option<String>,
    default_model: Option<String>,
}

impl OllamaProvider {
    pub fn new() -> Self;                              // localhost defaults
    pub fn with_base_url(base_url: &str) -> Self;
    pub fn with_config(base_url: &str, api_key: Option<String>, default_model: Option<String>) -> Self;
}

// Shared module (providers/openai_compat.rs):
pub fn to_openai_request(req: &CompletionRequest) -> serde_json::Value;
pub fn from_openai_response(json: serde_json::Value) -> Result<CompletionResponse, ProviderError>;
pub fn from_openai_stream_chunk(json: serde_json::Value) -> Result<Option<StreamEvent>, ProviderError>;
```

## Edge Cases
---
- `OllamaProvider::new()` defaults to `http://localhost:11434` with no API key
- Connection refused (Ollama not running) returns `ProviderError::Http`
- Stream interrupted mid-response yields `ProviderError::Http` then ends
- Response with empty choices array returns `ProviderError::Api`
- Tool calls with empty arguments `{}` are valid
- Request without API key succeeds against local Ollama (no auth header sent)

## Acceptance Criteria
---
- [x] OllamaProvider::new() creates a provider with localhost:11434 defaults
- [x] OllamaProvider::with_base_url() accepts a custom base URL
- [x] to_openai_request() maps CompletionRequest to OpenAI wire format
- [x] System prompt maps to a system message in the messages array
- [x] from_openai_response() maps OpenAI response to CompletionResponse
- [x] complete() sends POST to /v1/chat/completions and returns CompletionResponse
- [x] stream() sends POST with stream: true and yields StreamEvent items
- [x] Stream yields TextDelta events then Done with usage
- [x] Tool calls in response map to Content::ToolCall
- [x] No Authorization header when API key is None
- [x] Authorization header present when API key is set
- [x] HTTP errors map to ProviderError::Http
- [x] All types are Send + Sync

## Out of Scope
---
- Native Ollama API (chat, generate endpoints)
- Model management (pull, delete, list)
- Embeddings
- Connection health checks or retries

## Assumptions
---
- Ollama's OpenAI-compatible endpoint faithfully implements the OpenAI chat completions wire format
- The shared openai_compat module is created by whichever task lands first; the other reuses it
- wiremock tests are sufficient; integration tests against real Ollama are a separate concern
