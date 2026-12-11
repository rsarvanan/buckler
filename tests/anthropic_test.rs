use buckler::provider::{Provider, ProviderError, StreamEvent};
use buckler::providers::anthropic::{AnthropicConfig, AnthropicProvider};
use buckler::types::*;
use futures::StreamExt;
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn test_config(base_url: &str) -> AnthropicConfig {
    AnthropicConfig {
        api_key: "test-key".into(),
        base_url: base_url.into(),
        model: Some("claude-sonnet-4-5-20250514".into()),
    }
}

fn sample_request() -> CompletionRequest {
    CompletionRequest {
        model: "claude-sonnet-4-5-20250514".into(),
        messages: vec![Message::user("Hello")],
        system: Some("You are helpful.".into()),
        tools: vec![],
        temperature: Some(0.7),
        max_tokens: Some(1024),
        stop_sequences: None,
    }
}

// AC1: AnthropicProvider::new(config) creates a provider
#[test]
fn provider_construction() {
    let provider = AnthropicProvider::new(AnthropicConfig {
        api_key: "sk-test".into(),
        base_url: "https://api.anthropic.com".into(),
        model: None,
    });
    let _boxed: Box<dyn Provider> = Box::new(provider);
}

// AC2: complete() sends correct headers
#[tokio::test]
async fn complete_sends_correct_headers() {
    let server = MockServer::start().await;

    let response_body = serde_json::json!({
        "id": "msg_123",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hi there!"}],
        "model": "claude-sonnet-4-5-20250514",
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5}
    });

    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(header("x-api-key", "test-key"))
        .and(header("anthropic-version", "2023-06-01"))
        .and(header("content-type", "application/json"))
        .respond_with(ResponseTemplate::new(200).set_body_json(&response_body))
        .expect(1)
        .mount(&server)
        .await;

    let provider = AnthropicProvider::new(test_config(&server.uri()));
    let _resp = provider.complete(sample_request()).await.unwrap();
}

// AC3: complete() maps CompletionRequest to Anthropic JSON body
#[tokio::test]
async fn complete_maps_request_body() {
    let server = MockServer::start().await;

    let response_body = serde_json::json!({
        "id": "msg_123",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello!"}],
        "model": "claude-sonnet-4-5-20250514",
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5}
    });

    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(&response_body))
        .mount(&server)
        .await;

    let provider = AnthropicProvider::new(test_config(&server.uri()));
    let req = CompletionRequest {
        model: "claude-sonnet-4-5-20250514".into(),
        messages: vec![Message::user("Hello")],
        system: Some("Be concise.".into()),
        tools: vec![],
        temperature: Some(0.5),
        max_tokens: Some(512),
        stop_sequences: None,
    };
    let _resp = provider.complete(req).await.unwrap();

    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 1);
    let body: serde_json::Value = serde_json::from_slice(&requests[0].body).unwrap();
    assert_eq!(body["model"], "claude-sonnet-4-5-20250514");
    assert_eq!(body["system"], "Be concise.");
    assert_eq!(body["max_tokens"], 512);
    assert!(body["messages"].is_array());
}

// AC4: complete() maps Anthropic response to CompletionResponse
#[tokio::test]
async fn complete_maps_response() {
    let server = MockServer::start().await;

    let response_body = serde_json::json!({
        "id": "msg_123",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello!"}],
        "model": "claude-sonnet-4-5-20250514",
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 15, "output_tokens": 8}
    });

    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(&response_body))
        .mount(&server)
        .await;

    let provider = AnthropicProvider::new(test_config(&server.uri()));
    let resp = provider.complete(sample_request()).await.unwrap();

    assert_eq!(resp.message.role, Role::Assistant);
    assert_eq!(resp.model, "claude-sonnet-4-5-20250514");
    assert_eq!(resp.usage.input_tokens, 15);
    assert_eq!(resp.usage.output_tokens, 8);
    assert_eq!(resp.stop_reason, StopReason::EndTurn);

    if let Content::Text { text } = &resp.message.content[0] {
        assert_eq!(text, "Hello!");
    } else {
        panic!("expected Text content");
    }
}

// AC5: complete() maps tool_use blocks to Content::ToolCall
#[tokio::test]
async fn complete_maps_tool_use() {
    let server = MockServer::start().await;

    let response_body = serde_json::json!({
        "id": "msg_123",
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Let me search."},
            {"type": "tool_use", "id": "toolu_123", "name": "search", "input": {"query": "rust"}}
        ],
        "model": "claude-sonnet-4-5-20250514",
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 20, "output_tokens": 15}
    });

    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(&response_body))
        .mount(&server)
        .await;

    let provider = AnthropicProvider::new(test_config(&server.uri()));
    let resp = provider.complete(sample_request()).await.unwrap();

    assert_eq!(resp.message.content.len(), 2);
    assert_eq!(resp.stop_reason, StopReason::ToolUse);

    if let Content::ToolCall {
        id,
        name,
        arguments,
    } = &resp.message.content[1]
    {
        assert_eq!(id, "toolu_123");
        assert_eq!(name, "search");
        assert_eq!(arguments["query"], "rust");
    } else {
        panic!("expected ToolCall content");
    }
}

// AC6: Request maps Content::ToolResult to Anthropic tool_result
#[tokio::test]
async fn complete_maps_tool_result_in_request() {
    let server = MockServer::start().await;

    let response_body = serde_json::json!({
        "id": "msg_123",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Got it."}],
        "model": "claude-sonnet-4-5-20250514",
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 30, "output_tokens": 5}
    });

    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(&response_body))
        .mount(&server)
        .await;

    let provider = AnthropicProvider::new(test_config(&server.uri()));
    let req = CompletionRequest {
        model: "claude-sonnet-4-5-20250514".into(),
        messages: vec![
            Message::user("Search for rust"),
            Message {
                role: Role::Assistant,
                content: vec![Content::ToolCall {
                    id: "toolu_123".into(),
                    name: "search".into(),
                    arguments: serde_json::json!({"query": "rust"}),
                }],
            },
            Message {
                role: Role::User,
                content: vec![Content::ToolResult {
                    id: "toolu_123".into(),
                    content: "Found 10 results".into(),
                    is_error: false,
                }],
            },
        ],
        system: None,
        tools: vec![],
        temperature: None,
        max_tokens: Some(1024),
        stop_sequences: None,
    };
    let _resp = provider.complete(req).await.unwrap();

    let requests = server.received_requests().await.unwrap();
    let body: serde_json::Value = serde_json::from_slice(&requests[0].body).unwrap();
    let tool_result_msg = &body["messages"][2];
    assert_eq!(tool_result_msg["role"], "user");
    let content = &tool_result_msg["content"][0];
    assert_eq!(content["type"], "tool_result");
    assert_eq!(content["tool_use_id"], "toolu_123");
}

// AC7-AC8: stream() yields TextDelta incrementally and Done
#[tokio::test]
async fn stream_yields_text_and_done() {
    let server = MockServer::start().await;

    let sse_body = "\
event: message_start\n\
data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-sonnet-4-5-20250514\",\"stop_reason\":null,\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}}\n\n\
event: content_block_start\n\
data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n\
event: content_block_delta\n\
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello\"}}\n\n\
event: content_block_delta\n\
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\" world\"}}\n\n\
event: content_block_stop\n\
data: {\"type\":\"content_block_stop\",\"index\":0}\n\n\
event: message_delta\n\
data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}\n\n\
event: message_stop\n\
data: {\"type\":\"message_stop\"}\n\n";

    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse_body, "text/event-stream"))
        .mount(&server)
        .await;

    let provider = AnthropicProvider::new(test_config(&server.uri()));
    let mut stream = provider.stream(sample_request());

    let mut texts = Vec::new();
    let mut got_done = false;

    while let Some(event) = stream.next().await {
        match event.unwrap() {
            StreamEvent::TextDelta { text } => texts.push(text),
            StreamEvent::Done { stop_reason, usage } => {
                assert_eq!(stop_reason, StopReason::EndTurn);
                assert_eq!(usage.output_tokens, 5);
                got_done = true;
            }
            _ => {}
        }
    }

    assert_eq!(texts, vec!["Hello", " world"]);
    assert!(got_done, "expected Done event");
}

// AC9: stream() yields ToolCallStart, ToolCallDelta, ToolCallEnd with correct IDs
#[tokio::test]
async fn stream_yields_tool_call_events() {
    let server = MockServer::start().await;

    let sse_body = "\
event: message_start\n\
data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-sonnet-4-5-20250514\",\"stop_reason\":null,\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}}\n\n\
event: content_block_start\n\
data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_abc\",\"name\":\"get_weather\"}}\n\n\
event: content_block_delta\n\
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"city\\\": \\\"\"}}\n\n\
event: content_block_delta\n\
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"London\\\"}\"}}\n\n\
event: content_block_stop\n\
data: {\"type\":\"content_block_stop\",\"index\":0}\n\n\
event: message_delta\n\
data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":12}}\n\n\
event: message_stop\n\
data: {\"type\":\"message_stop\"}\n\n";

    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse_body, "text/event-stream"))
        .mount(&server)
        .await;

    let provider = AnthropicProvider::new(test_config(&server.uri()));
    let mut stream = provider.stream(sample_request());

    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event.unwrap());
    }

    // ToolCallStart with correct id and name
    assert!(matches!(&events[0], StreamEvent::ToolCallStart { id, name }
        if id == "toolu_abc" && name == "get_weather"));

    // ToolCallDelta with correct id (from content_block_start, not fabricated)
    assert!(matches!(&events[1], StreamEvent::ToolCallDelta { id, .. }
        if id == "toolu_abc"));
    assert!(matches!(&events[2], StreamEvent::ToolCallDelta { id, .. }
        if id == "toolu_abc"));

    // ToolCallEnd with correct id
    assert!(matches!(&events[3], StreamEvent::ToolCallEnd { id }
        if id == "toolu_abc"));

    // Done
    assert!(matches!(&events[4], StreamEvent::Done { stop_reason, .. }
        if *stop_reason == StopReason::ToolUse));
}

// Stream API error: 4xx during streaming yields ProviderError::Api
#[tokio::test]
async fn stream_handles_api_error() {
    let server = MockServer::start().await;

    let error_body = serde_json::json!({
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": "model not found"
        }
    });

    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(404).set_body_json(&error_body))
        .mount(&server)
        .await;

    let provider = AnthropicProvider::new(test_config(&server.uri()));
    let mut stream = provider.stream(sample_request());

    let first = stream.next().await.unwrap();
    match first {
        Err(ProviderError::Api { status, message }) => {
            assert_eq!(status, 404);
            assert!(message.contains("model not found"));
        }
        other => panic!("expected ProviderError::Api, got {:?}", other),
    }
}

// StreamClosed: stream ends without message_stop
#[tokio::test]
async fn stream_yields_stream_closed_on_incomplete() {
    let server = MockServer::start().await;

    // SSE that ends abruptly without message_stop
    let sse_body = "\
event: message_start\n\
data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-sonnet-4-5-20250514\",\"stop_reason\":null,\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}}\n\n\
event: content_block_delta\n\
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"partial\"}}\n\n";

    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse_body, "text/event-stream"))
        .mount(&server)
        .await;

    let provider = AnthropicProvider::new(test_config(&server.uri()));
    let mut stream = provider.stream(sample_request());

    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event);
    }

    // Should have TextDelta then StreamClosed error
    assert!(events.len() >= 2);
    let last = events.last().unwrap();
    assert!(
        matches!(last, Err(ProviderError::StreamClosed)),
        "expected StreamClosed, got {:?}",
        last
    );
}

// System-role messages in messages array go to top-level system field
#[tokio::test]
async fn system_role_messages_go_to_system_field() {
    let server = MockServer::start().await;

    let response_body = serde_json::json!({
        "id": "msg_123",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "OK"}],
        "model": "claude-sonnet-4-5-20250514",
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 2}
    });

    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(&response_body))
        .mount(&server)
        .await;

    let provider = AnthropicProvider::new(test_config(&server.uri()));
    let req = CompletionRequest {
        model: "claude-sonnet-4-5-20250514".into(),
        messages: vec![Message::system("You are a coder."), Message::user("Hello")],
        system: Some("Be concise.".into()),
        tools: vec![],
        temperature: None,
        max_tokens: Some(1024),
        stop_sequences: None,
    };
    let _resp = provider.complete(req).await.unwrap();

    let requests = server.received_requests().await.unwrap();
    let body: serde_json::Value = serde_json::from_slice(&requests[0].body).unwrap();

    // System field should combine both sources
    let system = body["system"].as_str().unwrap();
    assert!(system.contains("Be concise."));
    assert!(system.contains("You are a coder."));

    // Messages should NOT contain a system-role message
    let messages = body["messages"].as_array().unwrap();
    for msg in messages {
        assert_ne!(
            msg["role"], "system",
            "system-role message should not be in messages array"
        );
    }
}

// AC11: 4xx/5xx responses produce ProviderError::Api
#[tokio::test]
async fn complete_handles_api_error() {
    let server = MockServer::start().await;

    let error_body = serde_json::json!({
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": "max_tokens must be positive"
        }
    });

    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(400).set_body_json(&error_body))
        .mount(&server)
        .await;

    let provider = AnthropicProvider::new(test_config(&server.uri()));
    let result = provider.complete(sample_request()).await;

    match result {
        Err(ProviderError::Api { status, message }) => {
            assert_eq!(status, 400);
            assert!(message.contains("max_tokens"));
        }
        other => panic!("expected ProviderError::Api, got {:?}", other),
    }
}

// AC12: All types are Send + Sync
#[test]
fn anthropic_types_are_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<AnthropicConfig>();
    assert_send_sync::<AnthropicProvider>();
}
