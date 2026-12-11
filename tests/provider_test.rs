use buckler::provider::*;
use buckler::types::*;
use futures::StreamExt;

// AC6: ProviderError has Http, Api, Serialization, StreamClosed, Other variants
#[test]
fn provider_error_variants_exist() {
    let _ = ProviderError::Api {
        status: 400,
        message: "bad request".into(),
    };
    let serde_err = serde_json::from_str::<String>("not json").unwrap_err();
    let _ = ProviderError::Serialization { source: serde_err };
    let _ = ProviderError::StreamClosed;
    let _ = ProviderError::Other {
        message: "unknown".into(),
    };
}

// AC6: Http variant exists and wraps reqwest::Error
#[tokio::test]
async fn provider_error_http_variant() {
    let result = reqwest::get("http://localhost:1/nonexistent").await;
    if let Err(reqwest_err) = result {
        let err = ProviderError::Http {
            source: reqwest_err,
        };
        let display = format!("{}", err);
        assert!(display.contains("HTTP error"));
    }
}

// AC7: ProviderError implements std::error::Error and Display
#[test]
fn provider_error_is_error() {
    let err = ProviderError::Api {
        status: 429,
        message: "rate limited".into(),
    };
    let _: &dyn std::error::Error = &err;
    let display = format!("{}", err);
    assert!(!display.is_empty());
}

// AC4: StreamEvent has TextDelta, ToolCallStart, ToolCallDelta, ToolCallEnd, Done
#[test]
fn stream_event_variants_exist() {
    let _ = StreamEvent::TextDelta {
        text: "hello".into(),
    };
    let _ = StreamEvent::ToolCallStart {
        id: "c1".into(),
        name: "search".into(),
    };
    let _ = StreamEvent::ToolCallDelta {
        id: "c1".into(),
        arguments_delta: "{\"q\":".into(),
    };
    let _ = StreamEvent::ToolCallEnd { id: "c1".into() };
    let _ = StreamEvent::Done {
        usage: Usage {
            input_tokens: 10,
            output_tokens: 5,
        },
        stop_reason: StopReason::EndTurn,
    };
}

// AC5: Done variant carries Usage and StopReason
#[test]
fn stream_event_done_carries_usage_and_stop_reason() {
    let event = StreamEvent::Done {
        usage: Usage {
            input_tokens: 100,
            output_tokens: 50,
        },
        stop_reason: StopReason::ToolUse,
    };
    if let StreamEvent::Done { usage, stop_reason } = &event {
        assert_eq!(usage.input_tokens, 100);
        assert_eq!(usage.output_tokens, 50);
        assert_eq!(*stop_reason, StopReason::ToolUse);
    } else {
        panic!("expected Done");
    }
}

// AC8: Mock provider implements Provider trait
// AC9: Mock complete() returns a valid CompletionResponse
#[tokio::test]
async fn mock_provider_complete() {
    let provider = MockProvider::new();
    let request = CompletionRequest {
        model: "mock-model".into(),
        messages: vec![Message::user("hello")],
        system: None,
        tools: vec![],
        temperature: None,
        max_tokens: None,
        stop_sequences: None,
    };
    let response = provider.complete(request).await.unwrap();
    assert_eq!(response.message.role, Role::Assistant);
    assert!(!response.message.content.is_empty());
    assert_eq!(response.stop_reason, StopReason::EndTurn);
}

// AC10: Mock stream() yields TextDelta events then Done
#[tokio::test]
async fn mock_provider_stream() {
    let provider = MockProvider::new();
    let request = CompletionRequest {
        model: "mock-model".into(),
        messages: vec![Message::user("hello")],
        system: None,
        tools: vec![],
        temperature: None,
        max_tokens: None,
        stop_sequences: None,
    };
    let mut stream = provider.stream(request);
    let mut got_text = false;
    let mut got_done = false;
    while let Some(event) = stream.next().await {
        match event.unwrap() {
            StreamEvent::TextDelta { .. } => got_text = true,
            StreamEvent::Done { .. } => got_done = true,
            _ => {}
        }
    }
    assert!(got_text, "expected at least one TextDelta");
    assert!(got_done, "expected Done event");
}

// AC1, AC11: Provider trait is object-safe — Box<dyn Provider> works
#[tokio::test]
async fn provider_is_object_safe() {
    let provider: Box<dyn Provider> = Box::new(MockProvider::new());
    let request = CompletionRequest {
        model: "mock-model".into(),
        messages: vec![Message::user("test")],
        system: None,
        tools: vec![],
        temperature: None,
        max_tokens: None,
        stop_sequences: None,
    };
    let response = provider.complete(request).await.unwrap();
    assert_eq!(response.message.role, Role::Assistant);
}

// AC11: Box<dyn Provider> can call stream()
#[tokio::test]
async fn provider_object_safe_stream() {
    let provider: Box<dyn Provider> = Box::new(MockProvider::new());
    let request = CompletionRequest {
        model: "mock-model".into(),
        messages: vec![Message::user("test")],
        system: None,
        tools: vec![],
        temperature: None,
        max_tokens: None,
        stop_sequences: None,
    };
    let mut stream = provider.stream(request);
    let first = stream.next().await;
    assert!(first.is_some());
}

// AC12: All types are Send + Sync
#[test]
fn provider_types_are_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<StreamEvent>();
    assert_send_sync::<ProviderError>();
    assert_send_sync::<MockProvider>();
    assert_send_sync::<Box<dyn Provider>>();
}
