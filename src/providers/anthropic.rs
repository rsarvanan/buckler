use async_trait::async_trait;
use futures::stream::BoxStream;
use futures::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::provider::{Provider, ProviderError, StreamEvent};
use crate::types::*;

const ANTHROPIC_VERSION: &str = "2023-06-01";
const DEFAULT_MAX_TOKENS: u32 = 4096;

#[derive(Debug, Clone)]
pub struct AnthropicConfig {
    pub api_key: String,
    pub base_url: String,
    pub model: Option<String>,
}

impl Default for AnthropicConfig {
    fn default() -> Self {
        Self {
            api_key: String::new(),
            base_url: "https://api.anthropic.com".into(),
            model: None,
        }
    }
}

pub struct AnthropicProvider {
    config: AnthropicConfig,
    client: Client,
}

impl AnthropicProvider {
    pub fn new(config: AnthropicConfig) -> Self {
        Self {
            config,
            client: Client::new(),
        }
    }

    fn effective_model(&self, request_model: &str) -> String {
        if request_model.is_empty() {
            self.config
                .model
                .clone()
                .unwrap_or_else(|| "claude-sonnet-4-5-20250514".into())
        } else {
            request_model.to_string()
        }
    }

    fn build_request_body(&self, request: &CompletionRequest) -> AnthropicRequest {
        let model = self.effective_model(&request.model);

        // Filter out System-role messages — they belong in the top-level system field
        let messages: Vec<AnthropicMessage> = request
            .messages
            .iter()
            .filter(|m| m.role != Role::System)
            .map(|m| AnthropicMessage {
                role: match m.role {
                    Role::User | Role::Tool => "user".into(),
                    Role::Assistant => "assistant".into(),
                    Role::System => unreachable!("filtered above"),
                },
                content: m
                    .content
                    .iter()
                    .map(|c| match c {
                        Content::Text { text } => {
                            AnthropicContentBlock::Text { text: text.clone() }
                        }
                        Content::ToolCall {
                            id,
                            name,
                            arguments,
                        } => AnthropicContentBlock::ToolUse {
                            id: id.clone(),
                            name: name.clone(),
                            input: arguments.clone(),
                        },
                        Content::ToolResult {
                            id,
                            content,
                            is_error,
                        } => AnthropicContentBlock::ToolResult {
                            tool_use_id: id.clone(),
                            content: content.clone(),
                            is_error: Some(*is_error),
                        },
                        Content::Image { data } => match data {
                            ImageData::Base64 { base64, media_type } => {
                                AnthropicContentBlock::Image {
                                    source: AnthropicImageSource {
                                        source_type: "base64".into(),
                                        media_type: media_type.clone(),
                                        data: base64.clone(),
                                    },
                                }
                            }
                            ImageData::Url { url } => AnthropicContentBlock::Text {
                                text: format!("[image: {}]", url),
                            },
                        },
                    })
                    .collect(),
            })
            .collect();

        // Combine explicit system field with any System-role messages
        let system_from_messages: Vec<String> = request
            .messages
            .iter()
            .filter(|m| m.role == Role::System)
            .flat_map(|m| {
                m.content.iter().filter_map(|c| {
                    if let Content::Text { text } = c {
                        Some(text.clone())
                    } else {
                        None
                    }
                })
            })
            .collect();

        let system = match (&request.system, system_from_messages.is_empty()) {
            (Some(s), true) => Some(s.clone()),
            (Some(s), false) => Some(format!("{}\n{}", s, system_from_messages.join("\n"))),
            (None, false) => Some(system_from_messages.join("\n")),
            (None, true) => None,
        };

        let tools: Option<Vec<AnthropicTool>> = if request.tools.is_empty() {
            None
        } else {
            Some(
                request
                    .tools
                    .iter()
                    .map(|t| AnthropicTool {
                        name: t.name.clone(),
                        description: t.description.clone(),
                        input_schema: t.input_schema.clone(),
                    })
                    .collect(),
            )
        };

        AnthropicRequest {
            model,
            messages,
            system,
            max_tokens: request.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
            temperature: request.temperature,
            tools,
            stream: false,
        }
    }

    fn map_stop_reason(reason: &str) -> StopReason {
        match reason {
            "end_turn" => StopReason::EndTurn,
            "tool_use" => StopReason::ToolUse,
            "max_tokens" => StopReason::MaxTokens,
            "stop_sequence" => StopReason::StopSequence,
            _ => StopReason::EndTurn,
        }
    }

    fn map_response(resp: AnthropicResponse) -> CompletionResponse {
        let content: Vec<Content> = resp
            .content
            .into_iter()
            .map(|block| match block {
                AnthropicContentBlock::Text { text } => Content::Text { text },
                AnthropicContentBlock::ToolUse { id, name, input } => Content::ToolCall {
                    id,
                    name,
                    arguments: input,
                },
                AnthropicContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    is_error,
                } => Content::ToolResult {
                    id: tool_use_id,
                    content,
                    is_error: is_error.unwrap_or(false),
                },
                AnthropicContentBlock::Image { .. } => Content::Text {
                    text: "[image]".into(),
                },
            })
            .collect();

        CompletionResponse {
            message: Message {
                role: Role::Assistant,
                content,
            },
            model: resp.model,
            usage: Usage {
                input_tokens: resp.usage.input_tokens,
                output_tokens: resp.usage.output_tokens,
            },
            stop_reason: Self::map_stop_reason(&resp.stop_reason.unwrap_or_default()),
        }
    }
}

#[async_trait]
impl Provider for AnthropicProvider {
    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionResponse, ProviderError> {
        let body = self.build_request_body(&request);

        let response = self
            .client
            .post(format!("{}/v1/messages", self.config.base_url))
            .header("x-api-key", &self.config.api_key)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .header("content-type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| ProviderError::Http { source: e })?;

        let status = response.status();
        if !status.is_success() {
            let body_text = response.text().await.unwrap_or_default();
            let message = serde_json::from_str::<serde_json::Value>(&body_text)
                .ok()
                .and_then(|v| v["error"]["message"].as_str().map(String::from))
                .unwrap_or(body_text);
            return Err(ProviderError::Api {
                status: status.as_u16(),
                message,
            });
        }

        let anthropic_resp: AnthropicResponse = response
            .json()
            .await
            .map_err(|e| ProviderError::Http { source: e })?;

        Ok(Self::map_response(anthropic_resp))
    }

    fn stream(
        &self,
        request: CompletionRequest,
    ) -> BoxStream<'_, Result<StreamEvent, ProviderError>> {
        let mut body = self.build_request_body(&request);
        body.stream = true;

        let url = format!("{}/v1/messages", self.config.base_url);
        let api_key = self.config.api_key.clone();

        let stream = async_stream::stream! {
            let response = match self
                .client
                .post(&url)
                .header("x-api-key", &api_key)
                .header("anthropic-version", ANTHROPIC_VERSION)
                .header("content-type", "application/json")
                .json(&body)
                .send()
                .await
            {
                Ok(resp) => resp,
                Err(e) => {
                    yield Err(ProviderError::Http { source: e });
                    return;
                }
            };

            let status = response.status();
            if !status.is_success() {
                let body_text = response.text().await.unwrap_or_default();
                let message = serde_json::from_str::<serde_json::Value>(&body_text)
                    .ok()
                    .and_then(|v| v["error"]["message"].as_str().map(String::from))
                    .unwrap_or(body_text);
                yield Err(ProviderError::Api {
                    status: status.as_u16(),
                    message,
                });
                return;
            }

            // Incremental SSE parsing via bytes_stream
            let mut byte_stream = response.bytes_stream();
            let mut buffer = String::new();
            let mut input_tokens = 0u32;
            let mut output_tokens = 0u32;
            let mut final_stop_reason = StopReason::EndTurn;
            let mut got_message_stop = false;

            // Track tool_use block IDs: index -> id
            let mut tool_block_ids: HashMap<u64, String> = HashMap::new();

            while let Some(chunk_result) = byte_stream.next().await {
                let chunk = match chunk_result {
                    Ok(bytes) => match String::from_utf8(bytes.to_vec()) {
                        Ok(s) => s,
                        Err(_) => continue,
                    },
                    Err(e) => {
                        yield Err(ProviderError::Http { source: e });
                        return;
                    }
                };

                buffer.push_str(&chunk);

                // Process complete lines from buffer
                while let Some(newline_pos) = buffer.find('\n') {
                    let line = buffer[..newline_pos].trim().to_string();
                    buffer = buffer[newline_pos + 1..].to_string();

                    if !line.starts_with("data: ") {
                        continue;
                    }
                    let data = &line[6..];
                    let event: serde_json::Value = match serde_json::from_str(data) {
                        Ok(v) => v,
                        Err(_) => continue,
                    };

                    let event_type = event["type"].as_str().unwrap_or("");

                    match event_type {
                        "message_start" => {
                            if let Some(usage) = event["message"]["usage"].as_object() {
                                input_tokens = usage
                                    .get("input_tokens")
                                    .and_then(|v| v.as_u64())
                                    .unwrap_or(0) as u32;
                            }
                        }
                        "content_block_start" => {
                            let index = event["index"].as_u64().unwrap_or(0);
                            let block = &event["content_block"];
                            if block["type"].as_str() == Some("tool_use") {
                                let id = block["id"]
                                    .as_str()
                                    .unwrap_or("")
                                    .to_string();
                                let name = block["name"]
                                    .as_str()
                                    .unwrap_or("")
                                    .to_string();
                                tool_block_ids.insert(index, id.clone());
                                yield Ok(StreamEvent::ToolCallStart { id, name });
                            }
                        }
                        "content_block_delta" => {
                            let delta = &event["delta"];
                            let index = event["index"].as_u64().unwrap_or(0);
                            match delta["type"].as_str() {
                                Some("text_delta") => {
                                    if let Some(text) = delta["text"].as_str() {
                                        yield Ok(StreamEvent::TextDelta {
                                            text: text.into(),
                                        });
                                    }
                                }
                                Some("input_json_delta") => {
                                    if let Some(partial) = delta["partial_json"].as_str() {
                                        let id = tool_block_ids
                                            .get(&index)
                                            .cloned()
                                            .unwrap_or_else(|| format!("block_{}", index));
                                        yield Ok(StreamEvent::ToolCallDelta {
                                            id,
                                            arguments_delta: partial.into(),
                                        });
                                    }
                                }
                                _ => {}
                            }
                        }
                        "content_block_stop" => {
                            let index = event["index"].as_u64().unwrap_or(0);
                            if let Some(id) = tool_block_ids.remove(&index) {
                                yield Ok(StreamEvent::ToolCallEnd { id });
                            }
                        }
                        "message_delta" => {
                            if let Some(delta) = event["delta"].as_object() {
                                if let Some(reason) =
                                    delta.get("stop_reason").and_then(|v| v.as_str())
                                {
                                    final_stop_reason = Self::map_stop_reason(reason);
                                }
                            }
                            if let Some(usage) = event["usage"].as_object() {
                                output_tokens = usage
                                    .get("output_tokens")
                                    .and_then(|v| v.as_u64())
                                    .unwrap_or(0) as u32;
                            }
                        }
                        "message_stop" => {
                            got_message_stop = true;
                            yield Ok(StreamEvent::Done {
                                usage: Usage {
                                    input_tokens,
                                    output_tokens,
                                },
                                stop_reason: final_stop_reason.clone(),
                            });
                        }
                        _ => {}
                    }
                }
            }

            // If the stream ended without message_stop, yield StreamClosed
            if !got_message_stop {
                yield Err(ProviderError::StreamClosed);
            }
        };

        Box::pin(stream)
    }
}

// --- Anthropic wire format types ---

#[derive(Debug, Serialize)]
struct AnthropicRequest {
    model: String,
    messages: Vec<AnthropicMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<String>,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<AnthropicTool>>,
    stream: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct AnthropicMessage {
    role: String,
    content: Vec<AnthropicContentBlock>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type")]
enum AnthropicContentBlock {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    #[serde(rename = "tool_result")]
    ToolResult {
        tool_use_id: String,
        content: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        is_error: Option<bool>,
    },
    #[serde(rename = "image")]
    Image { source: AnthropicImageSource },
}

#[derive(Debug, Serialize, Deserialize)]
struct AnthropicImageSource {
    #[serde(rename = "type")]
    source_type: String,
    media_type: String,
    data: String,
}

#[derive(Debug, Serialize)]
struct AnthropicTool {
    name: String,
    description: String,
    input_schema: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct AnthropicResponse {
    #[allow(dead_code)]
    id: String,
    content: Vec<AnthropicContentBlock>,
    model: String,
    stop_reason: Option<String>,
    usage: AnthropicUsage,
}

#[derive(Debug, Deserialize)]
struct AnthropicUsage {
    input_tokens: u32,
    output_tokens: u32,
}
