use std::collections::VecDeque;
use std::sync::Mutex;

use async_trait::async_trait;
use futures::stream::BoxStream;
use raven::agent::{AgentLoopParams, AgentLoopResult};
use raven::provider::{Provider, ProviderError, StreamEvent};
use raven::tool::{Tool, ToolError, ToolRegistry};
use raven::types::*;

// --- Configurable mock provider ---

struct ScriptedProvider {
    responses: Mutex<VecDeque<CompletionResponse>>,
}

impl ScriptedProvider {
    fn new(responses: Vec<CompletionResponse>) -> Self {
        Self {
            responses: Mutex::new(VecDeque::from(responses)),
        }
    }
}

#[async_trait]
impl Provider for ScriptedProvider {
    async fn complete(
        &self,
        _request: CompletionRequest,
    ) -> Result<CompletionResponse, ProviderError> {
        let mut queue = self.responses.lock().unwrap();
        queue.pop_front().ok_or(ProviderError::Other {
            message: "no more scripted responses".into(),
        })
    }

    fn stream(
        &self,
        _request: CompletionRequest,
    ) -> BoxStream<'_, Result<StreamEvent, ProviderError>> {
        Box::pin(futures::stream::empty())
    }
}

// --- Test tools ---

struct AddTool;

#[async_trait]
impl Tool for AddTool {
    fn name(&self) -> &str {
        "add"
    }
    fn description(&self) -> &str {
        "Add two numbers"
    }
    fn schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "a": {"type": "number"},
                "b": {"type": "number"}
            },
            "required": ["a", "b"]
        })
    }
    async fn call(&self, args: serde_json::Value) -> Result<String, ToolError> {
        let a = args["a"]
            .as_f64()
            .ok_or(ToolError::InvalidArguments("missing a".into()))?;
        let b = args["b"]
            .as_f64()
            .ok_or(ToolError::InvalidArguments("missing b".into()))?;
        Ok(format!("{}", a + b))
    }
}

struct FailingTool;

#[async_trait]
impl Tool for FailingTool {
    fn name(&self) -> &str {
        "fail"
    }
    fn description(&self) -> &str {
        "Always fails"
    }
    fn schema(&self) -> serde_json::Value {
        serde_json::json!({"type": "object"})
    }
    async fn call(&self, _args: serde_json::Value) -> Result<String, ToolError> {
        Err(ToolError::ExecutionFailed("intentional failure".into()))
    }
}

fn default_params() -> AgentLoopParams {
    AgentLoopParams {
        model: "test-model".into(),
        system: None,
        temperature: None,
        max_tokens: Some(1024),
        stop_sequences: None,
        max_iterations: None,
    }
}

fn empty_registry() -> ToolRegistry {
    ToolRegistry::new()
}

fn registry_with_add() -> ToolRegistry {
    let mut reg = ToolRegistry::new();
    reg.register(Box::new(AddTool)).unwrap();
    reg
}

fn registry_with_add_and_fail() -> ToolRegistry {
    let mut reg = ToolRegistry::new();
    reg.register(Box::new(AddTool)).unwrap();
    reg.register(Box::new(FailingTool)).unwrap();
    reg
}

// AC1: Simple completion — no tool calls, returns immediately
#[tokio::test]
async fn agent_loop_simple_completion() {
    let provider = ScriptedProvider::new(vec![CompletionResponse {
        message: Message::assistant("hello"),
        model: "test".into(),
        usage: Usage {
            input_tokens: 5,
            output_tokens: 3,
        },
        stop_reason: StopReason::EndTurn,
    }]);
    let result = raven::agent::run_agent_loop(
        &provider,
        &empty_registry(),
        vec![Message::user("hi")],
        default_params(),
    )
    .await
    .unwrap();
    assert_eq!(result.iterations, 1);
    assert_eq!(result.messages.len(), 2); // user + assistant
    assert_eq!(result.messages[1].role, Role::Assistant);
}

// AC2, AC3, AC4, AC5: Single tool call round-trip
#[tokio::test]
async fn agent_loop_single_tool_call() {
    let provider = ScriptedProvider::new(vec![
        // First response: tool call
        CompletionResponse {
            message: Message {
                role: Role::Assistant,
                content: vec![Content::ToolCall {
                    id: "call_1".into(),
                    name: "add".into(),
                    arguments: serde_json::json!({"a": 1, "b": 2}),
                }],
            },
            model: "test".into(),
            usage: Usage {
                input_tokens: 10,
                output_tokens: 5,
            },
            stop_reason: StopReason::ToolUse,
        },
        // Second response: final answer after tool result
        CompletionResponse {
            message: Message::assistant("The sum is 3"),
            model: "test".into(),
            usage: Usage {
                input_tokens: 15,
                output_tokens: 5,
            },
            stop_reason: StopReason::EndTurn,
        },
    ]);
    let result = raven::agent::run_agent_loop(
        &provider,
        &registry_with_add(),
        vec![Message::user("what is 1 + 2?")],
        default_params(),
    )
    .await
    .unwrap();
    assert_eq!(result.iterations, 2);
    // Messages: user, assistant(tool_call), user(tool_result), assistant(text)
    assert_eq!(result.messages.len(), 4);
    // Check tool result was fed back
    if let Content::ToolResult {
        id,
        content,
        is_error,
    } = &result.messages[2].content[0]
    {
        assert_eq!(id, "call_1");
        assert_eq!(content, "3");
        assert!(!is_error);
    } else {
        panic!("expected ToolResult");
    }
}

// AC4: Loop terminates on MaxTokens
#[tokio::test]
async fn agent_loop_stops_on_max_tokens() {
    let provider = ScriptedProvider::new(vec![CompletionResponse {
        message: Message::assistant("partial"),
        model: "test".into(),
        usage: Usage {
            input_tokens: 5,
            output_tokens: 1024,
        },
        stop_reason: StopReason::MaxTokens,
    }]);
    let result = raven::agent::run_agent_loop(
        &provider,
        &empty_registry(),
        vec![Message::user("hi")],
        default_params(),
    )
    .await
    .unwrap();
    assert_eq!(result.iterations, 1);
}

// AC6: Unknown tool name → is_error: true, loop continues
#[tokio::test]
async fn agent_loop_unknown_tool() {
    let provider = ScriptedProvider::new(vec![
        // Tool call for unknown tool
        CompletionResponse {
            message: Message {
                role: Role::Assistant,
                content: vec![Content::ToolCall {
                    id: "call_1".into(),
                    name: "unknown_tool".into(),
                    arguments: serde_json::json!({}),
                }],
            },
            model: "test".into(),
            usage: Usage {
                input_tokens: 10,
                output_tokens: 5,
            },
            stop_reason: StopReason::ToolUse,
        },
        // Model recovers after seeing the error
        CompletionResponse {
            message: Message::assistant("I don't have that tool"),
            model: "test".into(),
            usage: Usage {
                input_tokens: 15,
                output_tokens: 5,
            },
            stop_reason: StopReason::EndTurn,
        },
    ]);
    let result = raven::agent::run_agent_loop(
        &provider,
        &empty_registry(),
        vec![Message::user("do something")],
        default_params(),
    )
    .await
    .unwrap();
    assert_eq!(result.iterations, 2);
    // Check that the error tool result was fed back
    if let Content::ToolResult {
        is_error, content, ..
    } = &result.messages[2].content[0]
    {
        assert!(is_error);
        assert!(content.contains("unknown tool"));
    } else {
        panic!("expected ToolResult with error");
    }
}

// AC7: Tool execution failure → is_error: true, loop continues
#[tokio::test]
async fn agent_loop_tool_execution_failure() {
    let provider = ScriptedProvider::new(vec![
        CompletionResponse {
            message: Message {
                role: Role::Assistant,
                content: vec![Content::ToolCall {
                    id: "call_1".into(),
                    name: "fail".into(),
                    arguments: serde_json::json!({}),
                }],
            },
            model: "test".into(),
            usage: Usage {
                input_tokens: 10,
                output_tokens: 5,
            },
            stop_reason: StopReason::ToolUse,
        },
        CompletionResponse {
            message: Message::assistant("The tool failed, sorry"),
            model: "test".into(),
            usage: Usage {
                input_tokens: 15,
                output_tokens: 5,
            },
            stop_reason: StopReason::EndTurn,
        },
    ]);
    let result = raven::agent::run_agent_loop(
        &provider,
        &registry_with_add_and_fail(),
        vec![Message::user("run fail tool")],
        default_params(),
    )
    .await
    .unwrap();
    assert_eq!(result.iterations, 2);
    if let Content::ToolResult {
        is_error, content, ..
    } = &result.messages[2].content[0]
    {
        assert!(is_error);
        assert!(content.contains("intentional failure"));
    } else {
        panic!("expected ToolResult with error");
    }
}

// AC8: Multiple tool calls in one response
#[tokio::test]
async fn agent_loop_multiple_tool_calls() {
    let provider = ScriptedProvider::new(vec![
        CompletionResponse {
            message: Message {
                role: Role::Assistant,
                content: vec![
                    Content::ToolCall {
                        id: "call_1".into(),
                        name: "add".into(),
                        arguments: serde_json::json!({"a": 1, "b": 2}),
                    },
                    Content::ToolCall {
                        id: "call_2".into(),
                        name: "add".into(),
                        arguments: serde_json::json!({"a": 10, "b": 20}),
                    },
                ],
            },
            model: "test".into(),
            usage: Usage {
                input_tokens: 10,
                output_tokens: 10,
            },
            stop_reason: StopReason::ToolUse,
        },
        CompletionResponse {
            message: Message::assistant("1+2=3 and 10+20=30"),
            model: "test".into(),
            usage: Usage {
                input_tokens: 20,
                output_tokens: 10,
            },
            stop_reason: StopReason::EndTurn,
        },
    ]);
    let result = raven::agent::run_agent_loop(
        &provider,
        &registry_with_add(),
        vec![Message::user("add 1+2 and 10+20")],
        default_params(),
    )
    .await
    .unwrap();
    assert_eq!(result.iterations, 2);
    // Each tool result is a separate Role::Tool message
    assert_eq!(result.messages[2].role, Role::Tool);
    assert_eq!(result.messages[3].role, Role::Tool);
    if let Content::ToolResult { content, .. } = &result.messages[2].content[0] {
        assert_eq!(content, "3");
    } else {
        panic!("expected first ToolResult");
    }
    if let Content::ToolResult { content, .. } = &result.messages[3].content[0] {
        assert_eq!(content, "30");
    } else {
        panic!("expected second ToolResult");
    }
}

// AC9: max_iterations stops the loop
#[tokio::test]
async fn agent_loop_max_iterations() {
    let provider = ScriptedProvider::new(vec![
        CompletionResponse {
            message: Message {
                role: Role::Assistant,
                content: vec![Content::ToolCall {
                    id: "call_1".into(),
                    name: "add".into(),
                    arguments: serde_json::json!({"a": 1, "b": 1}),
                }],
            },
            model: "test".into(),
            usage: Usage {
                input_tokens: 10,
                output_tokens: 5,
            },
            stop_reason: StopReason::ToolUse,
        },
        CompletionResponse {
            message: Message {
                role: Role::Assistant,
                content: vec![Content::ToolCall {
                    id: "call_2".into(),
                    name: "add".into(),
                    arguments: serde_json::json!({"a": 2, "b": 2}),
                }],
            },
            model: "test".into(),
            usage: Usage {
                input_tokens: 15,
                output_tokens: 5,
            },
            stop_reason: StopReason::ToolUse,
        },
        // This response should never be reached
        CompletionResponse {
            message: Message::assistant("done"),
            model: "test".into(),
            usage: Usage {
                input_tokens: 20,
                output_tokens: 5,
            },
            stop_reason: StopReason::EndTurn,
        },
    ]);
    let mut params = default_params();
    params.max_iterations = Some(2);
    let result = raven::agent::run_agent_loop(
        &provider,
        &registry_with_add(),
        vec![Message::user("keep adding")],
        params,
    )
    .await
    .unwrap();
    assert_eq!(result.iterations, 2);
}

// AC10: Send + Sync
#[test]
fn agent_loop_types_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<AgentLoopParams>();
    assert_send_sync::<AgentLoopResult>();
}

// Edge case: ToolUse stop_reason but no ToolCall content → treat as end
#[tokio::test]
async fn agent_loop_tool_use_no_tool_calls() {
    let provider = ScriptedProvider::new(vec![CompletionResponse {
        message: Message::assistant("I was going to call a tool but didn't"),
        model: "test".into(),
        usage: Usage {
            input_tokens: 5,
            output_tokens: 10,
        },
        stop_reason: StopReason::ToolUse,
    }]);
    let result = raven::agent::run_agent_loop(
        &provider,
        &empty_registry(),
        vec![Message::user("hi")],
        default_params(),
    )
    .await
    .unwrap();
    assert_eq!(result.iterations, 1);
}
