use crate::provider::{ProviderError, StreamEvent};
use crate::types::*;
use serde_json::{json, Value};

pub fn to_openai_request(req: &CompletionRequest, stream: bool) -> Value {
    let mut messages = Vec::new();

    if let Some(system) = &req.system {
        messages.push(json!({"role": "system", "content": system}));
    }

    for msg in &req.messages {
        let role = match msg.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        };

        let mut content_parts: Vec<Value> = Vec::new();
        let mut tool_calls: Vec<Value> = Vec::new();
        let mut tool_call_id: Option<&str> = None;
        let mut simple_text: Option<&str> = None;

        for c in &msg.content {
            match c {
                Content::Text { text } => {
                    simple_text = Some(text);
                    content_parts.push(json!({"type": "text", "text": text}));
                }
                Content::ToolCall {
                    id,
                    name,
                    arguments,
                } => {
                    tool_calls.push(json!({
                        "id": id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": arguments.to_string()
                        }
                    }));
                }
                Content::ToolResult { id, content, .. } => {
                    tool_call_id = Some(id);
                    simple_text = Some(content);
                }
                Content::Image { .. } => {}
            }
        }

        let mut msg_json = json!({"role": role});

        if !tool_calls.is_empty() {
            if let Some(text) = simple_text {
                msg_json["content"] = json!(text);
            }
            msg_json["tool_calls"] = json!(tool_calls);
        } else if let Some(id) = tool_call_id {
            msg_json["content"] = json!(simple_text.unwrap_or(""));
            msg_json["tool_call_id"] = json!(id);
        } else {
            msg_json["content"] = json!(simple_text.unwrap_or(""));
        }

        messages.push(msg_json);
    }

    let mut body = json!({
        "model": req.model,
        "messages": messages,
        "stream": stream
    });

    if let Some(temp) = req.temperature {
        body["temperature"] = json!(temp);
    }
    if let Some(max) = req.max_tokens {
        body["max_tokens"] = json!(max);
    }
    if let Some(stop) = &req.stop_sequences {
        body["stop"] = json!(stop);
    }

    if !req.tools.is_empty() {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema
                    }
                })
            })
            .collect();
        body["tools"] = json!(tools);
    }

    body
}

pub fn from_openai_response(json: Value, model: &str) -> Result<CompletionResponse, ProviderError> {
    let choices = json["choices"]
        .as_array()
        .ok_or_else(|| ProviderError::Api {
            status: 0,
            message: "missing choices".into(),
        })?;

    if choices.is_empty() {
        return Err(ProviderError::Api {
            status: 0,
            message: "empty choices array".into(),
        });
    }

    let choice = &choices[0];
    let msg = &choice["message"];
    let finish_reason = choice["finish_reason"].as_str().unwrap_or("stop");

    let mut content = Vec::new();

    if let Some(text) = msg["content"].as_str() {
        if !text.is_empty() {
            content.push(Content::Text {
                text: text.to_string(),
            });
        }
    }

    if let Some(tool_calls) = msg["tool_calls"].as_array() {
        for tc in tool_calls {
            let id = tc["id"].as_str().unwrap_or("").to_string();
            let name = tc["function"]["name"].as_str().unwrap_or("").to_string();
            let args_str = tc["function"]["arguments"].as_str().unwrap_or("{}");
            let arguments: Value = serde_json::from_str(args_str).unwrap_or_else(|_| json!({}));
            content.push(Content::ToolCall {
                id,
                name,
                arguments,
            });
        }
    }

    if content.is_empty() {
        content.push(Content::Text {
            text: String::new(),
        });
    }

    let stop_reason = match finish_reason {
        "stop" => StopReason::EndTurn,
        "tool_calls" | "function_call" => StopReason::ToolUse,
        "length" => StopReason::MaxTokens,
        _ => StopReason::EndTurn,
    };

    let usage = Usage {
        input_tokens: json["usage"]["prompt_tokens"].as_u64().unwrap_or(0) as u32,
        output_tokens: json["usage"]["completion_tokens"].as_u64().unwrap_or(0) as u32,
    };

    Ok(CompletionResponse {
        message: Message {
            role: Role::Assistant,
            content,
        },
        model: model.to_string(),
        usage,
        stop_reason,
    })
}

pub fn from_openai_stream_chunk(json: Value) -> Result<Option<StreamEvent>, ProviderError> {
    let choices = match json["choices"].as_array() {
        Some(c) if !c.is_empty() => c,
        _ => return Ok(None),
    };

    let choice = &choices[0];
    let delta = &choice["delta"];
    let finish_reason = choice["finish_reason"].as_str();

    if let Some(reason) = finish_reason {
        if !reason.is_empty() && reason != "null" {
            let stop_reason = match reason {
                "stop" => StopReason::EndTurn,
                "tool_calls" | "function_call" => StopReason::ToolUse,
                "length" => StopReason::MaxTokens,
                _ => StopReason::EndTurn,
            };
            let usage = Usage {
                input_tokens: json["usage"]["prompt_tokens"].as_u64().unwrap_or(0) as u32,
                output_tokens: json["usage"]["completion_tokens"].as_u64().unwrap_or(0) as u32,
            };
            return Ok(Some(StreamEvent::Done { usage, stop_reason }));
        }
    }

    if let Some(content) = delta["content"].as_str() {
        if !content.is_empty() {
            return Ok(Some(StreamEvent::TextDelta {
                text: content.to_string(),
            }));
        }
    }

    if let Some(tool_calls) = delta["tool_calls"].as_array() {
        for tc in tool_calls {
            let id = tc["id"].as_str().unwrap_or("").to_string();
            let name = tc["function"]["name"].as_str().unwrap_or("");
            let args_delta = tc["function"]["arguments"].as_str().unwrap_or("");

            if !name.is_empty() {
                return Ok(Some(StreamEvent::ToolCallStart {
                    id,
                    name: name.to_string(),
                }));
            }
            if !args_delta.is_empty() {
                return Ok(Some(StreamEvent::ToolCallDelta {
                    id,
                    arguments_delta: args_delta.to_string(),
                }));
            }
        }
    }

    Ok(None)
}
