---
id: ADR-00008
description: A Conversation struct that holds multi-turn message history, estimates token usage, truncates when approaching the context window, and builds CompletionRequests
authors: [rsarvanan]
superseded_by:
updated: 2026-12-11
tags: [conversation, history, token-counting]
---
# Conversation Struct

#spec

## Problem
---
- The agent loop passes raw `Vec<Message>` with no state management. There is no way to track token usage, truncate history, or manage system prompts across turns.

## Context
---
- Raven is a Rust agent harness for LLMs. The agent loop (ADR-00007) needs a stateful wrapper around message history.
- Token counting is provider-specific. This task uses a simple character-based estimation (4 chars ≈ 1 token) as a first pass.
- Context windows vary by model (4K to 1M tokens). The Conversation must be configurable.

## Design Decisions
---
1. How to estimate tokens?
	- Simple heuristic: `text.len() / 4`. Fast, no dependency.
	- Trade-off: inaccurate for non-English and special tokens. Acceptable as a first pass.
2. When to truncate?
	- When estimated total exceeds a configurable `max_tokens`. Remove oldest non-system messages first.
	- Trade-off: may lose important early context. Summary-based truncation deferred.
3. System prompt handling?
	- Stored separately. `to_completion_request()` puts it in `CompletionRequest.system`. Never truncated.
	- Trade-off: system prompt counts against token budget but is never removed.
4. Serialization?
	- serde Serialize/Deserialize on Conversation. JSON by default.
	- Trade-off: verbose. Acceptable.

## Types
---
```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Conversation {
    messages: Vec<Message>,
    system_prompt: Option<String>,
    max_tokens: usize,
}

impl Conversation {
    pub fn new(max_tokens: usize) -> Self;
    pub fn set_system(&mut self, prompt: &str);
    pub fn system(&self) -> Option<&str>;
    pub fn add_user_message(&mut self, text: &str);
    pub fn add_assistant_message(&mut self, text: &str);
    pub fn add_message(&mut self, message: Message);
    pub fn messages(&self) -> &[Message];
    pub fn clear(&mut self);
    pub fn estimate_tokens(&self) -> usize;
    pub fn estimate_message_tokens(message: &Message) -> usize;
    pub fn truncate(&mut self);
    pub fn to_completion_request(&self, model: &str, tools: Vec<ToolDefinition>) -> CompletionRequest;
}
```

## Edge Cases
---
- Conversation with no messages returns empty slice
- truncate() on empty conversation is a no-op
- truncate() never removes the system prompt
- clear() keeps system prompt, removes all messages

## Acceptance Criteria
---
- [x] Conversation struct with messages, system prompt, max_tokens
- [x] Add user/assistant/arbitrary messages
- [x] System prompt management
- [x] Token estimation (character-based heuristic)
- [x] Truncation (oldest first, preserves system prompt)
- [x] to_completion_request() builder
- [x] Serde round-trip
- [x] Send + Sync
- [x] 19 tests

## Out of Scope
---
- Persistence backends (ADR-00009)
- Conversation forking/branching
- Exact token counting

## Assumptions
---
- 4 chars per token is acceptable for estimation
- System prompt is always small relative to context window
