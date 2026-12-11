use buckler::provider::{Provider, StreamEvent};
use buckler::providers::ollama::OllamaProvider;
use buckler::providers::openai_compat;
use buckler::types::*;
use futures::StreamExt;
use serde_json::json;
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

// AC1: OllamaProvider::new() creates provider with localhost:11434 defaults
#[test]
fn ollama_new_defaults() {
    let provider = OllamaProvider::new();
    assert_eq!(provider.base_url(), "http://localhost:11434");
}

// AC2: OllamaProvider::with_base_url() accepts custom URL
#[test]
fn ollama_custom_base_url() {
    let provider = OllamaProvider::with_base_url("http://myhost:9999");
    assert_eq!(provider.base_url(), "http://myhost:9999");
}

// AC3: to_openai_request maps CompletionRequest to OpenAI wire format
#[test]
fn openai_compat_request_mapping() {
    let req = CompletionRequest {
        model: "llama3".into(),
        messages: vec![Message::user("hello")],
        system: None,
        tools: vec![],
        temperature: None,
        max_tokens: None,
        stop_sequences: None,
    };
    let json = openai_compat::to_openai_request(&req, &req.model, false);
    assert_eq!(json["model"], "llama3");
    assert_eq!(json["messages"][0]["role"], "user");
    assert_eq!(json["messages"][0]["content"], "hello");
    assert_eq!(json["stream"], false);
}

// AC4: System prompt maps to system message in messages array
#[test]
fn openai_compat_request_with_system() {
    let req = CompletionRequest {
        model: "llama3".into(),
        messages: vec![Message::user("hi")],
        system: Some("be helpful".into()),
        tools: vec![],
        temperature: None,
        max_tokens: None,
        stop_sequences: None,
    };
    let json = openai_compat::to_openai_request(&req, &req.model, false);
    assert_eq!(json["messages"][0]["role"], "system");
    assert_eq!(json["messages"][0]["content"], "be helpful");
    assert_eq!(json["messages"][1]["role"], "user");
}

// AC3: Request with temperature and max_tokens
#[test]
fn openai_compat_request_with_options() {
    let req = CompletionRequest {
        model: "llama3".into(),
        messages: vec![Message::user("hi")],
        system: None,
        tools: vec![],
        temperature: Some(0.7),
        max_tokens: Some(1024),
        stop_sequences: Some(vec!["STOP".into()]),
    };
    let json = openai_compat::to_openai_request(&req, &req.model, false);
    let temp = json["temperature"].as_f64().unwrap();
    assert!((temp - 0.7).abs() < 0.001, "expected ~0.7, got {}", temp);
    assert_eq!(json["max_tokens"], 1024);
    assert_eq!(json["stop"][0], "STOP");
}

// AC3: Request with tools
#[test]
fn openai_compat_request_with_tools() {
    let req = CompletionRequest {
        model: "llama3".into(),
        messages: vec![Message::user("what's the weather?")],
        system: None,
        tools: vec![ToolDefinition {
            name: "get_weather".into(),
            description: "Get weather".into(),
            input_schema: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
        }],
        temperature: None,
        max_tokens: None,
        stop_sequences: None,
    };
    let json = openai_compat::to_openai_request(&req, &req.model, false);
    assert_eq!(json["tools"][0]["type"], "function");
    assert_eq!(json["tools"][0]["function"]["name"], "get_weather");
}

// AC5: from_openai_response maps OpenAI response to CompletionResponse
#[test]
fn openai_compat_response_mapping() {
    let response_json = json!({
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "Hello!"
            },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5
        }
    });
    let resp = openai_compat::from_openai_response(response_json, "llama3").unwrap();
    assert_eq!(resp.message.role, Role::Assistant);
    if let Content::Text { text } = &resp.message.content[0] {
        assert_eq!(text, "Hello!");
    } else {
        panic!("expected Text content");
    }
    assert_eq!(resp.usage.input_tokens, 10);
    assert_eq!(resp.usage.output_tokens, 5);
    assert_eq!(resp.stop_reason, StopReason::EndTurn);
}

// AC9: Tool calls in response map to Content::ToolCall
#[test]
fn openai_compat_response_with_tool_calls() {
    let response_json = json!({
        "id": "chatcmpl-456",
        "object": "chat.completion",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": "{\"city\":\"London\"}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {
            "prompt_tokens": 15,
            "completion_tokens": 10
        }
    });
    let resp = openai_compat::from_openai_response(response_json, "llama3").unwrap();
    assert_eq!(resp.stop_reason, StopReason::ToolUse);
    let has_tool_call = resp
        .message
        .content
        .iter()
        .any(|c| matches!(c, Content::ToolCall { name, .. } if name == "get_weather"));
    assert!(has_tool_call, "expected a ToolCall content block");
}

// AC5: Empty choices returns error
#[test]
fn openai_compat_response_empty_choices() {
    let response_json = json!({
        "id": "chatcmpl-789",
        "object": "chat.completion",
        "choices": [],
        "usage": { "prompt_tokens": 5, "completion_tokens": 0 }
    });
    let result = openai_compat::from_openai_response(response_json, "llama3");
    assert!(result.is_err());
}

// AC8: Stream chunk parsing — text delta
#[test]
fn openai_compat_stream_text_delta() {
    let chunk = json!({
        "choices": [{
            "delta": { "content": "Hello" },
            "finish_reason": null
        }]
    });
    let event = openai_compat::from_openai_stream_chunk(chunk).unwrap();
    assert!(event.is_some());
    if let Some(buckler::provider::StreamEvent::TextDelta { text }) = event {
        assert_eq!(text, "Hello");
    } else {
        panic!("expected TextDelta");
    }
}

// AC8: Stream chunk parsing — done event
#[test]
fn openai_compat_stream_done() {
    let chunk = json!({
        "choices": [{
            "delta": {},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5
        }
    });
    let event = openai_compat::from_openai_stream_chunk(chunk).unwrap();
    assert!(event.is_some());
    if let Some(buckler::provider::StreamEvent::Done { usage, stop_reason }) = event {
        assert_eq!(usage.input_tokens, 10);
        assert_eq!(stop_reason, StopReason::EndTurn);
    } else {
        panic!("expected Done");
    }
}

// AC6: complete() sends POST and returns CompletionResponse
#[tokio::test]
async fn ollama_complete() {
    let mock_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "choices": [{
                "message": { "role": "assistant", "content": "Hi there!" },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 5, "completion_tokens": 3 }
        })))
        .mount(&mock_server)
        .await;

    let provider = OllamaProvider::with_base_url(&mock_server.uri());
    let request = CompletionRequest {
        model: "llama3".into(),
        messages: vec![Message::user("hello")],
        system: None,
        tools: vec![],
        temperature: None,
        max_tokens: None,
        stop_sequences: None,
    };
    let resp = provider.complete(request).await.unwrap();
    assert_eq!(resp.message.role, Role::Assistant);
    assert_eq!(resp.stop_reason, StopReason::EndTurn);
}

// AC10: No Authorization header when API key is None
#[tokio::test]
async fn ollama_no_auth_header() {
    let mock_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "choices": [{
                "message": { "role": "assistant", "content": "ok" },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 1, "completion_tokens": 1 }
        })))
        .mount(&mock_server)
        .await;

    let provider = OllamaProvider::with_base_url(&mock_server.uri());
    let request = CompletionRequest {
        model: "llama3".into(),
        messages: vec![Message::user("hi")],
        system: None,
        tools: vec![],
        temperature: None,
        max_tokens: None,
        stop_sequences: None,
    };
    let resp = provider.complete(request).await;
    assert!(resp.is_ok());

    let requests = mock_server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 1);
    assert!(
        !requests[0].headers.contains_key("Authorization"),
        "Authorization header should not be present when no API key is set"
    );
}

// AC11: Authorization header present when API key is set
#[tokio::test]
async fn ollama_with_auth_header() {
    let mock_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(header("Authorization", "Bearer test-key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "choices": [{
                "message": { "role": "assistant", "content": "ok" },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 1, "completion_tokens": 1 }
        })))
        .mount(&mock_server)
        .await;

    let provider = OllamaProvider::with_config(&mock_server.uri(), Some("test-key".into()), None);
    let request = CompletionRequest {
        model: "llama3".into(),
        messages: vec![Message::user("hi")],
        system: None,
        tools: vec![],
        temperature: None,
        max_tokens: None,
        stop_sequences: None,
    };
    let resp = provider.complete(request).await;
    assert!(resp.is_ok());
}

// AC12: HTTP error maps to ProviderError
#[tokio::test]
async fn ollama_http_error() {
    // Connect to a port that nothing listens on
    let provider = OllamaProvider::with_base_url("http://localhost:1");
    let request = CompletionRequest {
        model: "llama3".into(),
        messages: vec![Message::user("hi")],
        system: None,
        tools: vec![],
        temperature: None,
        max_tokens: None,
        stop_sequences: None,
    };
    let result = provider.complete(request).await;
    assert!(result.is_err());
}

// AC13: All types are Send + Sync
#[test]
fn ollama_types_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<OllamaProvider>();
}

// AC6: complete() via Box<dyn Provider>
#[tokio::test]
async fn ollama_as_dyn_provider() {
    let mock_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "choices": [{
                "message": { "role": "assistant", "content": "dyn!" },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 1, "completion_tokens": 1 }
        })))
        .mount(&mock_server)
        .await;

    let provider: Box<dyn Provider> = Box::new(OllamaProvider::with_base_url(&mock_server.uri()));
    let request = CompletionRequest {
        model: "llama3".into(),
        messages: vec![Message::user("hi")],
        system: None,
        tools: vec![],
        temperature: None,
        max_tokens: None,
        stop_sequences: None,
    };
    let resp = provider.complete(request).await.unwrap();
    assert_eq!(resp.message.role, Role::Assistant);
}

// E2E stream test: stream() sends POST with stream:true and yields events
#[tokio::test]
async fn ollama_stream_e2e() {
    let mock_server = MockServer::start().await;
    let sse_body = "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"},\"finish_reason\":null}]}\n\n\
                    data: {\"choices\":[{\"delta\":{\"content\":\" world\"},\"finish_reason\":null}]}\n\n\
                    data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2}}\n\n\
                    data: [DONE]\n\n";

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_string(sse_body)
                .insert_header("content-type", "text/event-stream"),
        )
        .mount(&mock_server)
        .await;

    let provider = OllamaProvider::with_base_url(&mock_server.uri());
    let request = CompletionRequest {
        model: "llama3".into(),
        messages: vec![Message::user("hi")],
        system: None,
        tools: vec![],
        temperature: None,
        max_tokens: None,
        stop_sequences: None,
    };

    let mut stream = provider.stream(request);
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event.unwrap());
    }

    assert!(
        events.len() >= 3,
        "expected at least 3 events, got {}",
        events.len()
    );
    assert!(matches!(&events[0], StreamEvent::TextDelta { text } if text == "Hello"));
    assert!(matches!(&events[1], StreamEvent::TextDelta { text } if text == " world"));
    assert!(matches!(
        &events[events.len() - 1],
        StreamEvent::Done { .. }
    ));
}

// Effective model: default_model is used when request.model is empty
#[tokio::test]
async fn ollama_default_model_sent_in_request() {
    let mock_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "choices": [{
                "message": { "role": "assistant", "content": "ok" },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 1, "completion_tokens": 1 }
        })))
        .mount(&mock_server)
        .await;

    let provider = OllamaProvider::with_config(&mock_server.uri(), None, Some("mistral".into()));
    let request = CompletionRequest {
        model: "".into(),
        messages: vec![Message::user("hi")],
        system: None,
        tools: vec![],
        temperature: None,
        max_tokens: None,
        stop_sequences: None,
    };
    let resp = provider.complete(request).await.unwrap();
    assert_eq!(resp.model, "mistral");

    let requests = mock_server.received_requests().await.unwrap();
    let body: serde_json::Value = serde_json::from_slice(&requests[0].body).unwrap();
    assert_eq!(
        body["model"], "mistral",
        "effective model should be sent in wire request"
    );
}
