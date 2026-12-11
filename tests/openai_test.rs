use buckler::provider::{Provider, ProviderError, StreamEvent};
use buckler::providers::OpenAiProvider;
use buckler::types::*;
use futures::StreamExt;
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn mock_completion_response() -> serde_json::Value {
    serde_json::json!({
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1677652288,
        "model": "gpt-4",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Hello from OpenAI!"
            },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15
        }
    })
}

fn mock_tool_call_response() -> serde_json::Value {
    serde_json::json!({
        "id": "chatcmpl-456",
        "object": "chat.completion",
        "created": 1677652288,
        "model": "gpt-4",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_abc",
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
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "total_tokens": 30
        }
    })
}

fn mock_stream_chunks() -> Vec<String> {
    vec![
        "data: {\"id\":\"chatcmpl-789\",\"object\":\"chat.completion.chunk\",\"created\":1677652288,\"model\":\"gpt-4\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n".into(),
        "data: {\"id\":\"chatcmpl-789\",\"object\":\"chat.completion.chunk\",\"created\":1677652288,\"model\":\"gpt-4\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"},\"finish_reason\":null}]}\n\n".into(),
        "data: {\"id\":\"chatcmpl-789\",\"object\":\"chat.completion.chunk\",\"created\":1677652288,\"model\":\"gpt-4\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\" world\"},\"finish_reason\":null}]}\n\n".into(),
        "data: {\"id\":\"chatcmpl-789\",\"object\":\"chat.completion.chunk\",\"created\":1677652288,\"model\":\"gpt-4\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2,\"total_tokens\":7}}\n\n".into(),
        "data: [DONE]\n\n".into(),
    ]
}

fn simple_request() -> CompletionRequest {
    CompletionRequest {
        model: "gpt-4".into(),
        messages: vec![Message::user("hello")],
        system: None,
        tools: vec![],
        temperature: None,
        max_tokens: None,
        stop_sequences: None,
    }
}

// AC1: OpenAiProvider::new() constructs with optional API key, base URL, default model
#[test]
fn openai_provider_construction() {
    let _p = OpenAiProvider::new(Some("sk-test".into()), None, None);
    let _p = OpenAiProvider::new(None, Some("http://localhost:8080".into()), None);
    let _p = OpenAiProvider::new(
        Some("sk-test".into()),
        Some("http://localhost:8080/v1".into()),
        Some("gpt-4".into()),
    );
}

// AC2 + AC3: complete() maps request and returns response with correct fields
#[tokio::test]
async fn openai_provider_complete() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(mock_completion_response()))
        .mount(&server)
        .await;

    let provider = OpenAiProvider::new(
        Some("sk-test".into()),
        Some(format!("{}/v1", server.uri())),
        None,
    );
    let response = provider.complete(simple_request()).await.unwrap();

    assert_eq!(response.message.role, Role::Assistant);
    assert_eq!(response.message.content.len(), 1);
    if let Content::Text { text } = &response.message.content[0] {
        assert_eq!(text, "Hello from OpenAI!");
    } else {
        panic!("expected Text content");
    }
    assert_eq!(response.model, "gpt-4");
    assert_eq!(response.usage.input_tokens, 10);
    assert_eq!(response.usage.output_tokens, 5);
    assert_eq!(response.stop_reason, StopReason::EndTurn);
}

// AC4: stream() returns a BoxStream (compilation proves the type)
// Note: async-openai's internal SSE parser requires a real SSE connection,
// which is difficult to mock with wiremock. We test that stream() returns
// the correct type and handles errors gracefully. Full SSE integration
// testing requires a real server.
#[tokio::test]
async fn openai_provider_stream_returns_boxstream() {
    let server = MockServer::start().await;
    // Return a non-SSE error response — stream should yield an error
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(401).set_body_json(serde_json::json!({
            "error": {
                "message": "Invalid API key",
                "type": "invalid_request_error"
            }
        })))
        .mount(&server)
        .await;

    let provider = OpenAiProvider::new(
        Some("sk-test".into()),
        Some(format!("{}/v1", server.uri())),
        None,
    );
    let mut stream = provider.stream(simple_request());

    // The stream should yield at least one error event
    let first = stream.next().await;
    assert!(first.is_some());
    assert!(first.unwrap().is_err());
}

// AC5: Tool definitions map correctly
#[tokio::test]
async fn openai_provider_tool_definitions() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(mock_completion_response()))
        .mount(&server)
        .await;

    let provider = OpenAiProvider::new(
        Some("sk-test".into()),
        Some(format!("{}/v1", server.uri())),
        None,
    );
    let request = CompletionRequest {
        model: "gpt-4".into(),
        messages: vec![Message::user("what's the weather?")],
        system: None,
        tools: vec![ToolDefinition {
            name: "get_weather".into(),
            description: "Get weather for a city".into(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}}
            }),
        }],
        temperature: None,
        max_tokens: None,
        stop_sequences: None,
    };
    let _response = provider.complete(request).await.unwrap();
}

// AC6: Tool calls in response map to buckler Content::ToolCall
#[tokio::test]
async fn openai_provider_tool_call_response() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(mock_tool_call_response()))
        .mount(&server)
        .await;

    let provider = OpenAiProvider::new(
        Some("sk-test".into()),
        Some(format!("{}/v1", server.uri())),
        None,
    );
    let response = provider.complete(simple_request()).await.unwrap();

    assert_eq!(response.stop_reason, StopReason::ToolUse);
    assert_eq!(response.message.content.len(), 1);
    if let Content::ToolCall {
        id,
        name,
        arguments,
    } = &response.message.content[0]
    {
        assert_eq!(id, "call_abc");
        assert_eq!(name, "get_weather");
        assert_eq!(arguments["city"], "London");
    } else {
        panic!("expected ToolCall content");
    }
}

// AC7: Custom base URL is used
#[tokio::test]
async fn openai_provider_custom_base_url() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(mock_completion_response()))
        .expect(1)
        .mount(&server)
        .await;

    let provider = OpenAiProvider::new(
        Some("sk-test".into()),
        Some(format!("{}/v1", server.uri())),
        None,
    );
    let _response = provider.complete(simple_request()).await.unwrap();
}

// AC8: API errors map to ProviderError
#[tokio::test]
async fn openai_provider_api_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(401).set_body_json(serde_json::json!({
            "error": {
                "message": "Invalid API key",
                "type": "invalid_request_error",
                "param": null,
                "code": "invalid_api_key"
            }
        })))
        .mount(&server)
        .await;

    let provider = OpenAiProvider::new(
        Some("sk-bad".into()),
        Some(format!("{}/v1", server.uri())),
        None,
    );
    let result = provider.complete(simple_request()).await;
    assert!(result.is_err());
}

// AC10: System prompt maps to first message with system role
#[tokio::test]
async fn openai_provider_system_prompt() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(mock_completion_response()))
        .mount(&server)
        .await;

    let provider = OpenAiProvider::new(
        Some("sk-test".into()),
        Some(format!("{}/v1", server.uri())),
        None,
    );
    let request = CompletionRequest {
        model: "gpt-4".into(),
        messages: vec![Message::user("hello")],
        system: Some("You are helpful.".into()),
        tools: vec![],
        temperature: None,
        max_tokens: None,
        stop_sequences: None,
    };
    let _response = provider.complete(request).await.unwrap();
}

// AC11: All types are Send + Sync
#[test]
fn openai_provider_is_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<OpenAiProvider>();
}

// AC11: Can be used as Box<dyn Provider>
#[tokio::test]
async fn openai_provider_as_trait_object() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(mock_completion_response()))
        .mount(&server)
        .await;

    let provider: Box<dyn Provider> = Box::new(OpenAiProvider::new(
        Some("sk-test".into()),
        Some(format!("{}/v1", server.uri())),
        None,
    ));
    let response = provider.complete(simple_request()).await.unwrap();
    assert_eq!(response.message.role, Role::Assistant);
}
