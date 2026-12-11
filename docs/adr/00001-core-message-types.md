---
id: ADR-00001
description: Define buckler-native message types (Role, Content, Message, CompletionRequest/Response) so provider implementations map to one shared format and calling code never touches provider-specific wire formats
authors: [rsarvanan]
superseded_by:
updated: 2026-12-11
tags: [types, serde, message]
---
# Core Message Types

#spec

## Problem
---
- Without shared types, every provider exposes its own message format, making it impossible to swap providers without rewriting conversation logic.

## Context
---
- Buckler is a lightweight Rust library for building LLM-powered agents across frontier APIs (Anthropic, OpenAI) and open-weight model servers (Ollama, vLLM, llama.cpp).
- Providers use different wire formats — Anthropic uses content block arrays, OpenAI uses a single content string with a separate tool_calls array.
- These types are buckler's foundation. Every other module depends on them.

## Design Decisions
---
1. How to represent content blocks?
	- Tagged enum with serde. Rejected: flat enum (loses named fields), trait objects (complicates serde).
	- Trade-off: adding a new content type requires updating the enum and every match arm across the codebase.
2. How to handle images?
	- Single `Image { data: ImageData }` variant with `ImageData::Base64 | Url`. Rejected: separate variants (doubles count).
	- Trade-off: nested enum adds one level of indirection when pattern matching on image content.
3. Single or multiple content blocks per message?
	- `Vec<Content>`. Matches provider reality — an assistant turn can mix text and tool calls. Rejected: single content.
	- Trade-off: simple text-only messages still require wrapping in a `Vec`, adding verbosity. Convenience constructors mitigate this.
4. Where does the system prompt go?
	- Separate `system` field on request. Matches Anthropic directly. Rejected: system-as-first-message (needs extraction per provider).
	- Trade-off: OpenAI provider must inject system as a first message during mapping, since OpenAI expects it in the messages array.
5. What type for ToolCall arguments?
	- `serde_json::Value`. Simpler than generics, sufficient for all providers.
	- Trade-off: no compile-time validation of tool arguments. Malformed JSON is caught at runtime, not build time.

## Types
---
```rust
pub enum Role { System, User, Assistant, Tool }
pub enum StopReason { EndTurn, ToolUse, MaxTokens, StopSequence }
pub enum ImageData {
    Base64 { base64: String, media_type: String },
    Url { url: String },
}
pub enum Content {
    Text { text: String },
    ToolCall { id: String, name: String, arguments: Value },
    ToolResult { id: String, content: String, is_error: bool },
    Image { data: ImageData },
}
pub struct Usage { pub input_tokens: u32, pub output_tokens: u32 }
pub struct ToolDefinition { pub name: String, pub description: String, pub input_schema: Value }
pub struct Message { pub role: Role, pub content: Vec<Content> }
pub struct CompletionRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub system: Option<String>,       // separate from messages for Anthropic compat
    pub tools: Vec<ToolDefinition>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub stop_sequences: Option<Vec<String>>,
}
pub struct CompletionResponse {
    pub message: Message,
    pub model: String,
    pub usage: Usage,
    pub stop_reason: StopReason,
}
```
- Convenience constructors: `Message::user(text)`, `Message::system(text)`, `Message::assistant(text)`
- All types: `Debug + Clone + PartialEq + Serialize + Deserialize + Send + Sync`
- Optional fields skip serialization when None
- All types round-trip through serde_json

## Edge Cases
---
- Unknown enum strings fail deserialization (not silently accepted)
- `ToolCall` with empty arguments `{}` is valid
- `ToolResult` with `is_error: true` is valid
- `Message` with empty content `vec![]` is valid
- `CompletionRequest` with empty `tools` and all None optionals is valid

## Acceptance Criteria
---
- [x] Enum serialization: Role to lowercase, StopReason to snake_case
- [x] All types round-trip through serde_json
- [x] Message convenience constructors produce correct role and single text content
- [x] Message supports multiple content blocks
- [x] CompletionRequest optional fields skip when None
- [x] All types are Send + Sync
- [x] 27 tests covering construction, serialization, edge cases, and type safety

## Out of Scope
---
- Provider wire format mapping (each provider owns its conversion)
- Streaming event types (provider trait task)
- Embedding types (future feature)
- Token counting (conversation manager feature)

## Assumptions
---
- `serde_json::Value` for arguments and schemas — sufficient for all current providers
- `PartialEq` via serde_json::Value equality — acceptable for JSON, not for floating-point edge cases
- No `Eq` on types containing `f32` or `Value`
