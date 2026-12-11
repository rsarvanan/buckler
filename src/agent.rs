use crate::provider::{Provider, ProviderError};
use crate::tool::ToolRegistry;
use crate::types::*;

#[derive(Debug, Clone)]
pub struct AgentLoopParams {
    pub model: String,
    pub system: Option<String>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub stop_sequences: Option<Vec<String>>,
    pub max_iterations: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct AgentLoopResult {
    pub messages: Vec<Message>,
    pub iterations: u32,
}

pub async fn run_agent_loop(
    provider: &dyn Provider,
    registry: &ToolRegistry,
    initial_messages: Vec<Message>,
    params: AgentLoopParams,
) -> Result<AgentLoopResult, ProviderError> {
    let mut messages = initial_messages;
    let mut iterations: u32 = 0;
    let tool_definitions = registry.list_definitions();

    loop {
        if let Some(max) = params.max_iterations {
            if iterations >= max {
                break;
            }
        }

        let request = CompletionRequest {
            model: params.model.clone(),
            messages: messages.clone(),
            system: params.system.clone(),
            tools: tool_definitions.clone(),
            temperature: params.temperature,
            max_tokens: params.max_tokens,
            stop_sequences: params.stop_sequences.clone(),
        };

        let response = provider.complete(request).await?;
        iterations += 1;

        messages.push(response.message.clone());

        match response.stop_reason {
            StopReason::ToolUse => {
                let tool_calls: Vec<_> = response
                    .message
                    .content
                    .iter()
                    .filter_map(|c| match c {
                        Content::ToolCall {
                            id,
                            name,
                            arguments,
                        } => Some((id.clone(), name.clone(), arguments.clone())),
                        _ => None,
                    })
                    .collect();

                if tool_calls.is_empty() {
                    break;
                }

                let mut results = Vec::new();
                for (id, name, arguments) in tool_calls {
                    match registry.dispatch(&name, arguments).await {
                        Ok(output) => {
                            results.push(Content::ToolResult {
                                id,
                                content: output,
                                is_error: false,
                            });
                        }
                        Err(err) => {
                            results.push(Content::ToolResult {
                                id,
                                content: err.to_string(),
                                is_error: true,
                            });
                        }
                    }
                }

                messages.push(Message {
                    role: Role::User,
                    content: results,
                });
            }
            StopReason::EndTurn | StopReason::MaxTokens | StopReason::StopSequence => {
                break;
            }
        }
    }

    Ok(AgentLoopResult {
        messages,
        iterations,
    })
}
