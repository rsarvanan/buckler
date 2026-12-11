---
id: ADR-00002
description: Define an async Provider trait so calling code works against any LLM backend (Anthropic, Ollama, OpenAI-compat) through one interface, with both batch and streaming completions
authors: [rsarvanan]
superseded_by:
updated: 2026-12-11
tags: [provider, async-trait, streaming]
---
# Provider Trait

#spec

## Problem
---
- Buckler has shared message types but no abstraction over LLM backends. Without a common trait, calling code must know which provider it talks to, making it impossible to swap providers or test against a mock.

## Context
---
- Buckler is a Rust agent harness that talks to frontier APIs (Anthropic, OpenAI) and open-weight servers (Ollama, vLLM, llama.cpp).
- The core message types (ADR-00001) define the shared language. This trait defines the shared interface.
- Three provider implementations will implement this trait. The trait must be object-safe for dynamic dispatch via `Box<dyn Provider>`.

## Design Decisions
---
1. Native async fn in trait or `async_trait` crate?
	- `async_trait` on the trait definition for object safety. Native async fn in trait (Rust 1.75+) doesn't support `dyn Trait` dispatch.
	- Trade-off: macro overhead on the trait and every impl. Negligible — the crate is lightweight and standard practice.
2. How to return a stream?
	- `Pin<Box<dyn Stream<Item = Result<StreamEvent, ProviderError>> + Send>>`, aliased as `BoxStream`. Object-safe, works with trait objects.
	- Trade-off: one heap allocation per stream call. Irrelevant for network-bound LLM calls.
3. What events does the stream produce?
	- `TextDelta`, `ToolCallStart`, `ToolCallDelta`, `ToolCallEnd`, `Done`. Covers the common pattern across Anthropic SSE and OpenAI streaming.
	- Trade-off: providers must map their streaming format to these events. Each provider owns that mapping.
4. Error type?
	- `ProviderError` enum with `thiserror`. Variants: `Http`, `Api`, `Serialization`, `StreamClosed`, `Other`.
	- Trade-off: adds `thiserror` dependency. Standard, lightweight.
5. Config on the trait?
	- No. Model is per-request in `CompletionRequest.model`. Provider config (API key, base URL) is set at construction, not on the trait.
	- Trade-off: no way to introspect a provider's capabilities at runtime. Acceptable — callers know which provider they constructed.

## Types
---
```rust
use async_trait::async_trait;
use futures::stream::BoxStream;

#[async_trait]
pub trait Provider: Send + Sync {
    async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse, ProviderError>;
    fn stream(&self, request: CompletionRequest) -> BoxStream<'_, Result<StreamEvent, ProviderError>>;
}

pub enum StreamEvent {
    TextDelta { text: String },
    ToolCallStart { id: String, name: String },
    ToolCallDelta { id: String, arguments_delta: String },
    ToolCallEnd { id: String },
    Done { usage: Usage, stop_reason: StopReason },
}

pub enum ProviderError {
    Http { source: reqwest::Error },
    Api { status: u16, message: String },
    Serialization { source: serde_json::Error },
    StreamClosed,
    Other { message: String },
}
```
- `Provider` is object-safe — usable as `Box<dyn Provider>`
- `StreamEvent` derives `Debug, Clone`
- `ProviderError` derives `Debug` only (`reqwest::Error` does not implement Clone)
- `ProviderError` implements `std::error::Error` via `thiserror`
- `stream()` is not async — it returns a stream immediately, events arrive asynchronously

## Edge Cases
---
- `complete()` with an empty messages list returns `ProviderError::Api`, not panic
- `stream()` that encounters a network error mid-stream yields `Err(ProviderError::Http)` then ends
- `stream()` must always eventually yield `Done` or an `Err` — no infinite hanging
- A mock provider must be constructable without network access

## Acceptance Criteria
---
- [x] Provider trait compiles with async_trait and is object-safe
- [x] complete() and stream() have correct signatures
- [x] StreamEvent has all 5 variants, Done carries Usage and StopReason
- [x] ProviderError has all 5 variants, implements Error and Display
- [x] MockProvider implements Provider trait
- [x] Box<dyn Provider> can call complete() and stream()
- [x] All types are Send + Sync
- [x] 10 tests covering trait, mock, object safety, and error types

## Out of Scope
---
- Concrete provider implementations (Anthropic, Ollama, OpenAI)
- Embedding support (future feature)
- Model routing or provider selection logic (future feature)
- Retry logic or rate limiting (application concern)

## Assumptions
---
- `reqwest::Error` in `ProviderError::Http` — all providers will use reqwest for HTTP
- `stream()` returns a `BoxStream` synchronously; the stream itself is async
