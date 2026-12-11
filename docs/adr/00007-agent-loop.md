---
id: ADR-00007
description: Wire Provider and ToolRegistry into an agent loop that sends requests, dispatches tool calls, feeds results back, and repeats until the model stops calling tools
authors: [rsarvanan]
superseded_by:
updated: 2026-12-11
tags: [agent, loop, tool-dispatch]
---
# Agent Loop

#spec

## Problem
---
- Raven has a Provider trait and a ToolRegistry, but no way to run a multi-turn tool-using agent. Without an agent loop, the caller must manually check for tool calls, dispatch them, build tool result messages, and re-send — boilerplate that every agent needs.

## Context
---
- Raven is a Rust agent harness for LLMs. The Provider trait (ADR-00002) sends requests. The ToolRegistry (ADR-00006) dispatches tool calls.
- The agent loop is the core of raven — it automates the request → tool call → dispatch → result → re-request cycle.
- Both Anthropic and OpenAI use the same pattern: the model responds with tool calls (stop_reason: ToolUse), the client executes them and sends results back as a user message with ToolResult content blocks.

## Design Decisions
---
1. Function or struct for the agent loop?
	- Stateless async function: `run_agent_loop(provider, registry, messages, request_params)`. Composable, no object lifecycle.
	- Trade-off: no built-in state between invocations. The conversation manager (feature 003) handles persistence.
2. How to handle tool results in message history?
	- Append a user message containing `Content::ToolResult` for each tool call. Matches Anthropic and OpenAI patterns.
	- Trade-off: message history grows with each round-trip. Conversation manager handles truncation.
3. What to do with unknown tool calls?
	- Return a `Content::ToolResult` with `is_error: true` and an error message. Do not abort the loop — let the model recover.
	- Trade-off: the model may retry the same bad call. A max iteration limit (caller-imposed) prevents infinite loops.
4. What to do when tool execution fails?
	- Same as unknown: `Content::ToolResult` with `is_error: true`. The loop continues.
	- Trade-off: the model sees the error and can adapt. Better than aborting silently.
5. Streaming variant?
	- Deferred. The batch `run_agent_loop()` is the MVP. Streaming can be added later without changing the batch API.
	- Trade-off: no streaming agent loop in this task.

## Types
---
```rust
pub struct AgentLoopParams {
    pub model: String,
    pub system: Option<String>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub stop_sequences: Option<Vec<String>>,
    pub max_iterations: Option<u32>,
}

pub struct AgentLoopResult {
    pub messages: Vec<Message>,
    pub iterations: u32,
}

pub async fn run_agent_loop(
    provider: &dyn Provider,
    registry: &ToolRegistry,
    initial_messages: Vec<Message>,
    params: AgentLoopParams,
) -> Result<AgentLoopResult, ProviderError>;
```
- `AgentLoopParams` holds request config shared across all iterations
- `AgentLoopResult` returns the full message history and iteration count
- `max_iterations` is an optional safety limit — `None` means no limit

## Edge Cases
---
- Unknown tool name → ToolResult with is_error: true, loop continues
- Tool execution fails → ToolResult with is_error: true, loop continues
- Multiple tool calls in one response → dispatch all, return all results in one user message
- Empty messages list → valid, the first request is sent with no history
- max_iterations reached → return current state, no error
- Provider returns ToolUse stop_reason but no ToolCall content blocks → treat as EndTurn

## Acceptance Criteria
---
- [x] run_agent_loop() sends requests and returns responses
- [x] Tool calls dispatched via ToolRegistry, results fed back as user messages
- [x] Loop terminates on EndTurn, MaxTokens, or StopSequence
- [x] Unknown tools and failed tools produce is_error: true results (loop continues)
- [x] Multiple tool calls in one response all dispatched
- [x] max_iterations stops the loop when reached
- [x] Returns full message history and iteration count
- [x] All types Send + Sync
- [x] 9 tests with scripted mock provider

## Out of Scope
---
- Streaming agent loop (follow-up task)
- Conversation persistence (feature 003)
- Human-in-the-loop approval
- Parallel tool execution (sequential for now)

## Assumptions
---
- MockProvider can be extended to return configurable responses per call (stateful mock needed for testing)
- The caller owns the initial messages and can inspect the returned history
