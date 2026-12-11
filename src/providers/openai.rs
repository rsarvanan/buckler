use async_openai::{
    config::OpenAIConfig,
    types::{
        ChatCompletionMessageToolCall, ChatCompletionRequestAssistantMessage,
        ChatCompletionRequestAssistantMessageContent, ChatCompletionRequestMessage,
        ChatCompletionRequestSystemMessage, ChatCompletionRequestSystemMessageContent,
        ChatCompletionRequestToolMessage, ChatCompletionRequestToolMessageContent,
        ChatCompletionRequestUserMessage, ChatCompletionRequestUserMessageContent,
        ChatCompletionResponseMessage, ChatCompletionTool, ChatCompletionToolType, CompletionUsage,
        CreateChatCompletionRequest, CreateChatCompletionStreamResponse, FinishReason,
        FunctionObject, Role as OaiRole,
    },
    Client,
};
use async_trait::async_trait;
use futures::stream::BoxStream;
use futures::StreamExt;

use crate::provider::{Provider, ProviderError, StreamEvent};
use crate::types::{
    CompletionRequest, CompletionResponse, Content, Message, Role, StopReason, ToolDefinition,
    Usage,
};

pub struct OpenAiProvider {
    client: Client<OpenAIConfig>,
    default_model: Option<String>,
}

impl OpenAiProvider {
    pub fn new(
        api_key: Option<String>,
        base_url: Option<String>,
        default_model: Option<String>,
    ) -> Self {
        let mut config = OpenAIConfig::new();
        if let Some(key) = api_key {
            config = config.with_api_key(key);
        }
        if let Some(url) = base_url {
            config = config.with_api_base(url);
        }
        Self {
            client: Client::with_config(config),
            default_model,
        }
    }
}

fn oai_role_to_buckler(role: &OaiRole) -> Role {
    match role {
        OaiRole::System => Role::System,
        OaiRole::User => Role::User,
        OaiRole::Assistant => Role::Assistant,
        OaiRole::Tool => Role::Tool,
        OaiRole::Function => Role::Tool,
    }
}

fn buckler_message_to_oai(msg: &Message) -> ChatCompletionRequestMessage {
    match msg.role {
        Role::System => {
            let text = msg
                .content
                .iter()
                .filter_map(|c| match c {
                    Content::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("");
            ChatCompletionRequestMessage::System(ChatCompletionRequestSystemMessage {
                content: ChatCompletionRequestSystemMessageContent::Text(text),
                name: None,
            })
        }
        Role::User => {
            let text = msg
                .content
                .iter()
                .filter_map(|c| match c {
                    Content::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("");
            ChatCompletionRequestMessage::User(ChatCompletionRequestUserMessage {
                content: ChatCompletionRequestUserMessageContent::Text(text),
                name: None,
            })
        }
        Role::Assistant => {
            let text_parts: Vec<&str> = msg
                .content
                .iter()
                .filter_map(|c| match c {
                    Content::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            let tool_calls: Vec<ChatCompletionMessageToolCall> = msg
                .content
                .iter()
                .filter_map(|c| match c {
                    Content::ToolCall {
                        id,
                        name,
                        arguments,
                    } => Some(ChatCompletionMessageToolCall {
                        id: id.clone(),
                        r#type: ChatCompletionToolType::Function,
                        function: async_openai::types::FunctionCall {
                            name: name.clone(),
                            arguments: arguments.to_string(),
                        },
                    }),
                    _ => None,
                })
                .collect();

            let content = if text_parts.is_empty() {
                None
            } else {
                Some(ChatCompletionRequestAssistantMessageContent::Text(
                    text_parts.join(""),
                ))
            };

            ChatCompletionRequestMessage::Assistant(ChatCompletionRequestAssistantMessage {
                content,
                name: None,
                tool_calls: if tool_calls.is_empty() {
                    None
                } else {
                    Some(tool_calls)
                },
                refusal: None,
                audio: None,
                #[allow(deprecated)]
                function_call: None,
            })
        }
        Role::Tool => {
            let (tool_call_id, content_text) = msg
                .content
                .iter()
                .find_map(|c| match c {
                    Content::ToolResult { id, content, .. } => Some((id.clone(), content.clone())),
                    _ => None,
                })
                .unwrap_or_else(|| {
                    let text = msg
                        .content
                        .iter()
                        .filter_map(|c| match c {
                            Content::Text { text } => Some(text.as_str()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join("");
                    ("unknown".to_string(), text)
                });
            ChatCompletionRequestMessage::Tool(ChatCompletionRequestToolMessage {
                content: ChatCompletionRequestToolMessageContent::Text(content_text),
                tool_call_id,
            })
        }
    }
}

fn oai_response_to_buckler(
    resp_msg: &ChatCompletionResponseMessage,
    model: &str,
    usage: Option<&CompletionUsage>,
    finish_reason: Option<FinishReason>,
) -> CompletionResponse {
    let mut content_blocks = Vec::new();

    if let Some(text) = &resp_msg.content {
        if !text.is_empty() {
            content_blocks.push(Content::Text { text: text.clone() });
        }
    }

    if let Some(tool_calls) = &resp_msg.tool_calls {
        for tc in tool_calls {
            let arguments: serde_json::Value =
                serde_json::from_str(&tc.function.arguments).unwrap_or(serde_json::json!({}));
            content_blocks.push(Content::ToolCall {
                id: tc.id.clone(),
                name: tc.function.name.clone(),
                arguments,
            });
        }
    }

    let role = oai_role_to_buckler(&resp_msg.role);
    let buckler_usage = usage
        .map(|u| Usage {
            input_tokens: u.prompt_tokens,
            output_tokens: u.completion_tokens,
        })
        .unwrap_or(Usage {
            input_tokens: 0,
            output_tokens: 0,
        });

    let stop_reason = match finish_reason {
        Some(FinishReason::Stop) | Some(FinishReason::ContentFilter) => StopReason::EndTurn,
        Some(FinishReason::ToolCalls) | Some(FinishReason::FunctionCall) => StopReason::ToolUse,
        Some(FinishReason::Length) => StopReason::MaxTokens,
        None => StopReason::EndTurn,
    };

    CompletionResponse {
        message: Message {
            role,
            content: content_blocks,
        },
        model: model.to_string(),
        usage: buckler_usage,
        stop_reason,
    }
}

fn buckler_tool_to_oai(tool: &ToolDefinition) -> ChatCompletionTool {
    ChatCompletionTool {
        r#type: ChatCompletionToolType::Function,
        function: FunctionObject {
            name: tool.name.clone(),
            description: Some(tool.description.clone()),
            parameters: Some(tool.input_schema.clone()),
            strict: None,
        },
    }
}

fn build_oai_request(
    request: &CompletionRequest,
    default_model: Option<&str>,
) -> CreateChatCompletionRequest {
    let mut messages: Vec<ChatCompletionRequestMessage> = Vec::new();

    if let Some(system) = &request.system {
        messages.push(ChatCompletionRequestMessage::System(
            ChatCompletionRequestSystemMessage {
                content: ChatCompletionRequestSystemMessageContent::Text(system.clone()),
                name: None,
            },
        ));
    }

    for msg in &request.messages {
        messages.push(buckler_message_to_oai(msg));
    }

    let tools = if request.tools.is_empty() {
        None
    } else {
        Some(request.tools.iter().map(buckler_tool_to_oai).collect())
    };

    let model = if request.model.is_empty() {
        default_model.unwrap_or("gpt-4").to_string()
    } else {
        request.model.clone()
    };

    #[allow(deprecated)]
    CreateChatCompletionRequest {
        model,
        messages,
        temperature: request.temperature,
        max_tokens: request.max_tokens,
        stop: request
            .stop_sequences
            .as_ref()
            .map(|s| async_openai::types::Stop::StringArray(s.clone())),
        tools,
        stream: None,
        stream_options: None,
        store: None,
        reasoning_effort: None,
        metadata: None,
        frequency_penalty: None,
        logit_bias: None,
        logprobs: None,
        top_logprobs: None,
        max_completion_tokens: None,
        n: None,
        modalities: None,
        prediction: None,
        audio: None,
        presence_penalty: None,
        response_format: None,
        seed: None,
        service_tier: None,
        top_p: None,
        tool_choice: None,
        parallel_tool_calls: None,
        user: None,
        function_call: None,
        functions: None,
    }
}

fn map_openai_error(e: async_openai::error::OpenAIError) -> ProviderError {
    match e {
        async_openai::error::OpenAIError::Reqwest(re) => ProviderError::Http { source: re },
        async_openai::error::OpenAIError::ApiError(ae) => ProviderError::Api {
            status: 0,
            message: ae.message,
        },
        async_openai::error::OpenAIError::JSONDeserialize(je) => {
            ProviderError::Serialization { source: je }
        }
        async_openai::error::OpenAIError::StreamError(msg) => ProviderError::Other { message: msg },
        other => ProviderError::Other {
            message: other.to_string(),
        },
    }
}

pub fn openai_map_stream_chunk(chunk: &CreateChatCompletionStreamResponse) -> Vec<StreamEvent> {
    let mut events = Vec::new();
    for choice in &chunk.choices {
        if let Some(content) = &choice.delta.content {
            if !content.is_empty() {
                events.push(StreamEvent::TextDelta {
                    text: content.clone(),
                });
            }
        }
        if let Some(tool_calls) = &choice.delta.tool_calls {
            for tc in tool_calls {
                if let Some(func) = &tc.function {
                    if let Some(name) = &func.name {
                        events.push(StreamEvent::ToolCallStart {
                            id: tc.id.clone().unwrap_or_default(),
                            name: name.clone(),
                        });
                    }
                    if let Some(args) = &func.arguments {
                        if !args.is_empty() {
                            events.push(StreamEvent::ToolCallDelta {
                                id: tc.id.clone().unwrap_or_default(),
                                arguments_delta: args.clone(),
                            });
                        }
                    }
                }
            }
        }
        if let Some(FinishReason::Stop)
        | Some(FinishReason::ToolCalls)
        | Some(FinishReason::Length) = choice.finish_reason
        {
            let stop_reason = match choice.finish_reason {
                Some(FinishReason::Stop) => StopReason::EndTurn,
                Some(FinishReason::ToolCalls) => StopReason::ToolUse,
                Some(FinishReason::Length) => StopReason::MaxTokens,
                _ => StopReason::EndTurn,
            };
            let usage = chunk
                .usage
                .as_ref()
                .map(|u| Usage {
                    input_tokens: u.prompt_tokens,
                    output_tokens: u.completion_tokens,
                })
                .unwrap_or(Usage {
                    input_tokens: 0,
                    output_tokens: 0,
                });
            events.push(StreamEvent::Done { usage, stop_reason });
        }
    }
    events
}

#[async_trait]
impl Provider for OpenAiProvider {
    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionResponse, ProviderError> {
        let oai_request = build_oai_request(&request, self.default_model.as_deref());
        let response = self
            .client
            .chat()
            .create(oai_request)
            .await
            .map_err(map_openai_error)?;

        let choice = response.choices.first().ok_or_else(|| ProviderError::Api {
            status: 0,
            message: "No choices in response".into(),
        })?;

        Ok(oai_response_to_buckler(
            &choice.message,
            &response.model,
            response.usage.as_ref(),
            choice.finish_reason,
        ))
    }

    fn stream(
        &self,
        request: CompletionRequest,
    ) -> BoxStream<'_, Result<StreamEvent, ProviderError>> {
        let mut oai_request = build_oai_request(&request, self.default_model.as_deref());
        oai_request.stream = Some(true);
        oai_request.stream_options = Some(async_openai::types::ChatCompletionStreamOptions {
            include_usage: true,
        });

        let stream = async_stream::stream! {
            let oai_stream = match self.client.chat().create_stream(oai_request).await {
                Ok(s) => s,
                Err(e) => {
                    yield Err(map_openai_error(e));
                    return;
                }
            };

            futures::pin_mut!(oai_stream);

            while let Some(result) = oai_stream.next().await {
                match result {
                    Ok(chunk) => {
                        for event in openai_map_stream_chunk(&chunk) {
                            yield Ok(event);
                        }
                    }
                    Err(e) => {
                        yield Err(map_openai_error(e));
                        return;
                    }
                }
            }
        };

        Box::pin(stream)
    }
}
