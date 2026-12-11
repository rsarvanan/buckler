---
id: ADR-00006
description: Define an async Tool trait and ToolRegistry for provider-agnostic tool definitions, schema generation via schemars, and dispatch by name
authors: [rsarvanan]
superseded_by:
updated: 2026-12-11
tags: [tools, registry, schemars]
---
# Tool Trait and Registry

#spec

## Problem
---
- LLM providers return tool calls as JSON (name + arguments), but there is no way to map these to Rust functions. Without a registry, every consumer must hand-write dispatch logic per tool and per provider.

## Context
---
- Raven is a Rust agent harness with a unified Provider trait across Anthropic, Ollama, and OpenAI-compatible backends.
- The core types (ADR-00001) include `ToolDefinition` (name, description, input_schema) and `Content::ToolCall`/`Content::ToolResult`. This task defines the runtime that connects them.
- Tools must be async — real tools make network calls, run commands, or read files.

## Design Decisions
---
1. Sync schema + async call, or everything async?
	- Schema generation is sync (`fn schema()`) — it's type reflection. Only `call()` is async.
	- Trade-off: schema can't be generated dynamically from an async source. Acceptable — schemas are static.
2. How does call() receive arguments?
	- `serde_json::Value`. Matches what the LLM sends. The tool deserializes internally.
	- Trade-off: no compile-time validation at the call site. Runtime validation inside the tool.
3. What does call() return?
	- `Result<String, ToolError>`. String maps directly to `Content::ToolResult`. Errors become `is_error: true`.
	- Trade-off: tools return text only, not structured data. Structured output can be JSON in the string.
4. How are tools stored?
	- `HashMap<String, Box<dyn Tool>>`. Lookup by name, dynamic dispatch.
	- Trade-off: one heap allocation per tool. Negligible — registries hold few tools.
5. Schema generation approach?
	- Tools return `serde_json::Value` from `schema()`. They can use `schemars::schema_for!()` or hand-write JSON. The trait doesn't mandate schemars.
	- Trade-off: no enforced schema correctness at compile time. The LLM validates at runtime.

## Types
---
```rust
use async_trait::async_trait;

#[async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    fn schema(&self) -> serde_json::Value;
    async fn call(&self, args: serde_json::Value) -> Result<String, ToolError>;
}

#[derive(Debug, thiserror::Error)]
pub enum ToolError {
    #[error("Invalid arguments: {0}")]
    InvalidArguments(String),
    #[error("Execution failed: {0}")]
    ExecutionFailed(String),
    #[error("{0}")]
    Other(String),
}

pub struct ToolRegistry {
    tools: HashMap<String, Box<dyn Tool>>,
}

impl ToolRegistry {
    pub fn new() -> Self;
    pub fn register(&mut self, tool: Box<dyn Tool>) -> Result<(), ToolError>;
    pub fn get(&self, name: &str) -> Option<&dyn Tool>;
    pub async fn dispatch(&self, name: &str, args: serde_json::Value) -> Result<String, ToolError>;
    pub fn list_definitions(&self) -> Vec<ToolDefinition>;
}
```

## Edge Cases
---
- Registering a tool with a name that already exists returns `ToolError::Other("duplicate tool name")`
- Dispatching a tool name not in the registry returns `ToolError::Other("unknown tool")`
- Dispatching with invalid arguments — the tool returns `ToolError::InvalidArguments`
- A tool that panics in `call()` — not handled; caller is responsible for catch_unwind if needed
- An empty registry returns an empty `Vec<ToolDefinition>` from `list_definitions()`

## Acceptance Criteria
---
- [x] Tool trait compiles with async_trait, is object-safe
- [x] Tool trait has name(), description(), schema(), call() methods
- [x] ToolError has InvalidArguments, ExecutionFailed, Other variants
- [x] ToolRegistry register, get, dispatch, list_definitions all work
- [x] Duplicate name registration returns error
- [x] Unknown tool dispatch returns error
- [x] Schema generation via schemars works in test tools
- [x] All types Send + Sync
- [x] 19 tests covering trait, registry, dispatch, errors, and schema

## Out of Scope
---
- Proc macro for tool definition (`#[raven_tool]`)
- Agent loop integration (ADR-00007)
- Tool approval/confirmation flow
- Parallel tool execution

## Assumptions
---
- `serde_json::Value` for tool arguments and schema — same decision as ADR-00001 for ToolDefinition
- Tools are registered once at startup and don't change — no remove() or replace() needed yet
- Tool names are unique strings, case-sensitive
