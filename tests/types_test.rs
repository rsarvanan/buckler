use buckler::types::*;

// AC1: Role variants serialize to lowercase (R1)
#[test]
fn role_serializes_to_lowercase() {
    assert_eq!(serde_json::to_string(&Role::User).unwrap(), "\"user\"");
    assert_eq!(serde_json::to_string(&Role::System).unwrap(), "\"system\"");
    assert_eq!(
        serde_json::to_string(&Role::Assistant).unwrap(),
        "\"assistant\""
    );
    assert_eq!(serde_json::to_string(&Role::Tool).unwrap(), "\"tool\"");
}

// Edge case: unknown Role string fails deserialization (R1)
#[test]
fn role_rejects_unknown_string() {
    assert!(serde_json::from_str::<Role>("\"unknown\"").is_err());
    assert!(serde_json::from_str::<Role>("\"admin\"").is_err());
}

// AC2: Role round-trips (R1, R12)
#[test]
fn role_round_trip() {
    for role in [Role::System, Role::User, Role::Assistant, Role::Tool] {
        let json = serde_json::to_string(&role).unwrap();
        let back: Role = serde_json::from_str(&json).unwrap();
        assert_eq!(role, back);
    }
}

// AC3: StopReason serializes to snake_case (R2)
#[test]
fn stop_reason_serializes_to_snake_case() {
    assert_eq!(
        serde_json::to_string(&StopReason::EndTurn).unwrap(),
        "\"end_turn\""
    );
    assert_eq!(
        serde_json::to_string(&StopReason::ToolUse).unwrap(),
        "\"tool_use\""
    );
    assert_eq!(
        serde_json::to_string(&StopReason::MaxTokens).unwrap(),
        "\"max_tokens\""
    );
    assert_eq!(
        serde_json::to_string(&StopReason::StopSequence).unwrap(),
        "\"stop_sequence\""
    );
}

// Edge case: unknown StopReason string fails deserialization (R2)
#[test]
fn stop_reason_rejects_unknown_string() {
    assert!(serde_json::from_str::<StopReason>("\"unknown\"").is_err());
    assert!(serde_json::from_str::<StopReason>("\"timeout\"").is_err());
}

// AC4: StopReason round-trips (R2, R12)
#[test]
fn stop_reason_round_trip() {
    for reason in [
        StopReason::EndTurn,
        StopReason::ToolUse,
        StopReason::MaxTokens,
        StopReason::StopSequence,
    ] {
        let json = serde_json::to_string(&reason).unwrap();
        let back: StopReason = serde_json::from_str(&json).unwrap();
        assert_eq!(reason, back);
    }
}

// AC5: Usage stores token counts (R3)
#[test]
fn usage_stores_token_counts() {
    let usage = Usage {
        input_tokens: 100,
        output_tokens: 50,
    };
    assert_eq!(usage.input_tokens, 100);
    assert_eq!(usage.output_tokens, 50);
    let json = serde_json::to_string(&usage).unwrap();
    let back: Usage = serde_json::from_str(&json).unwrap();
    assert_eq!(usage, back);
}

// AC6: Content::Text holds a string (R5)
#[test]
fn content_text() {
    let c = Content::Text {
        text: "hello".into(),
    };
    if let Content::Text { text } = &c {
        assert_eq!(text, "hello");
    } else {
        panic!("expected Text");
    }
}

// AC7: Content::ToolCall holds id, name, arguments (R5)
#[test]
fn content_tool_call() {
    let c = Content::ToolCall {
        id: "call_1".into(),
        name: "get_weather".into(),
        arguments: serde_json::json!({"city": "London"}),
    };
    if let Content::ToolCall {
        id,
        name,
        arguments,
    } = &c
    {
        assert_eq!(id, "call_1");
        assert_eq!(name, "get_weather");
        assert_eq!(arguments["city"], "London");
    } else {
        panic!("expected ToolCall");
    }
}

// AC7 edge case: empty arguments is valid (R5)
#[test]
fn content_tool_call_empty_arguments() {
    let c = Content::ToolCall {
        id: "call_2".into(),
        name: "noop".into(),
        arguments: serde_json::json!({}),
    };
    if let Content::ToolCall { arguments, .. } = &c {
        assert!(arguments.as_object().unwrap().is_empty());
    }
}

// AC8: Content::ToolResult holds id, content, is_error (R5)
#[test]
fn content_tool_result() {
    let c = Content::ToolResult {
        id: "call_1".into(),
        content: "22°C".into(),
        is_error: false,
    };
    if let Content::ToolResult {
        id,
        content,
        is_error,
    } = &c
    {
        assert_eq!(id, "call_1");
        assert_eq!(content, "22°C");
        assert!(!is_error);
    } else {
        panic!("expected ToolResult");
    }
}

// AC8 edge case: is_error true (R5)
#[test]
fn content_tool_result_error() {
    let c = Content::ToolResult {
        id: "call_1".into(),
        content: "not found".into(),
        is_error: true,
    };
    if let Content::ToolResult { is_error, .. } = &c {
        assert!(is_error);
    }
}

// AC9: Content::Image with Base64 (R4, R5)
#[test]
fn content_image_base64() {
    let c = Content::Image {
        data: ImageData::Base64 {
            base64: "abc=".into(),
            media_type: "image/png".into(),
        },
    };
    if let Content::Image {
        data: ImageData::Base64 { base64, media_type },
    } = &c
    {
        assert_eq!(base64, "abc=");
        assert_eq!(media_type, "image/png");
    } else {
        panic!("expected Image Base64");
    }
}

// AC9: Content::Image with Url (R4, R5)
#[test]
fn content_image_url() {
    let c = Content::Image {
        data: ImageData::Url {
            url: "https://example.com/img.png".into(),
        },
    };
    if let Content::Image {
        data: ImageData::Url { url },
    } = &c
    {
        assert_eq!(url, "https://example.com/img.png");
    } else {
        panic!("expected Image Url");
    }
}

// AC10: Content round-trips (R5, R12)
#[test]
fn content_round_trip() {
    let cases: Vec<Content> = vec![
        Content::Text {
            text: "hello".into(),
        },
        Content::ToolCall {
            id: "c1".into(),
            name: "search".into(),
            arguments: serde_json::json!({"q": "rust"}),
        },
        Content::ToolResult {
            id: "c1".into(),
            content: "found".into(),
            is_error: false,
        },
        Content::Image {
            data: ImageData::Url {
                url: "https://example.com/img.png".into(),
            },
        },
    ];
    for c in cases {
        let json = serde_json::to_string(&c).unwrap();
        let back: Content = serde_json::from_str(&json).unwrap();
        assert_eq!(c, back);
    }
}

// AC11: ToolDefinition holds fields (R6)
#[test]
fn tool_definition_fields() {
    let tool = ToolDefinition {
        name: "get_weather".into(),
        description: "Get current weather".into(),
        input_schema: serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}}}),
    };
    assert_eq!(tool.name, "get_weather");
    let json = serde_json::to_string(&tool).unwrap();
    let back: ToolDefinition = serde_json::from_str(&json).unwrap();
    assert_eq!(tool, back);
}

// AC12: Message::user() (R7)
#[test]
fn message_user() {
    let msg = Message::user("hello");
    assert_eq!(msg.role, Role::User);
    assert_eq!(msg.content.len(), 1);
    if let Content::Text { text } = &msg.content[0] {
        assert_eq!(text, "hello");
    } else {
        panic!("expected Text");
    }
}

// AC13: Message::system() (R7)
#[test]
fn message_system() {
    let msg = Message::system("you are helpful");
    assert_eq!(msg.role, Role::System);
    assert_eq!(msg.content.len(), 1);
}

// AC14: Message::assistant() (R7)
#[test]
fn message_assistant() {
    let msg = Message::assistant("sure");
    assert_eq!(msg.role, Role::Assistant);
    assert_eq!(msg.content.len(), 1);
}

// AC15: Message supports multiple content blocks (R7)
#[test]
fn message_multi_content() {
    let msg = Message {
        role: Role::Assistant,
        content: vec![
            Content::Text {
                text: "Let me check.".into(),
            },
            Content::ToolCall {
                id: "c1".into(),
                name: "search".into(),
                arguments: serde_json::json!({"q": "rust"}),
            },
        ],
    };
    assert_eq!(msg.content.len(), 2);
}

// AC15 edge case: empty content is valid (R7)
#[test]
fn message_empty_content() {
    let msg = Message {
        role: Role::User,
        content: vec![],
    };
    assert_eq!(msg.content.len(), 0);
}

// AC16: Message round-trips (R7, R12)
#[test]
fn message_round_trip() {
    let msg = Message::user("test");
    let json = serde_json::to_string(&msg).unwrap();
    let back: Message = serde_json::from_str(&json).unwrap();
    assert_eq!(msg, back);
}

// AC17: CompletionRequest minimal (R8)
#[test]
fn completion_request_minimal() {
    let req = CompletionRequest {
        model: "claude-sonnet-5-5".into(),
        messages: vec![Message::user("hi")],
        system: None,
        tools: vec![],
        temperature: None,
        max_tokens: None,
        stop_sequences: None,
    };
    assert_eq!(req.model, "claude-sonnet-5-5");
    assert_eq!(req.messages.len(), 1);
    let json = serde_json::to_string(&req).unwrap();
    assert!(!json.contains("system"));
    assert!(!json.contains("temperature"));
}

// AC18: CompletionRequest with options round-trips (R8, R12)
#[test]
fn completion_request_full_round_trip() {
    let req = CompletionRequest {
        model: "llama3".into(),
        messages: vec![Message::user("hello")],
        system: Some("be concise".into()),
        tools: vec![ToolDefinition {
            name: "calc".into(),
            description: "calculator".into(),
            input_schema: serde_json::json!({"type": "object"}),
        }],
        temperature: Some(0.7),
        max_tokens: Some(1024),
        stop_sequences: Some(vec!["STOP".into()]),
    };
    let json = serde_json::to_string(&req).unwrap();
    let back: CompletionRequest = serde_json::from_str(&json).unwrap();
    assert_eq!(req, back);
}

// AC19: CompletionResponse fields (R9)
#[test]
fn completion_response_fields() {
    let resp = CompletionResponse {
        message: Message::assistant("hello"),
        model: "claude-sonnet-5-5".into(),
        usage: Usage {
            input_tokens: 10,
            output_tokens: 5,
        },
        stop_reason: StopReason::EndTurn,
    };
    assert_eq!(resp.model, "claude-sonnet-5-5");
    assert_eq!(resp.usage.input_tokens, 10);
    assert_eq!(resp.stop_reason, StopReason::EndTurn);
}

// AC20: CompletionResponse round-trips (R9, R12)
#[test]
fn completion_response_round_trip() {
    let resp = CompletionResponse {
        message: Message::assistant("ok"),
        model: "test".into(),
        usage: Usage {
            input_tokens: 1,
            output_tokens: 1,
        },
        stop_reason: StopReason::MaxTokens,
    };
    let json = serde_json::to_string(&resp).unwrap();
    let back: CompletionResponse = serde_json::from_str(&json).unwrap();
    assert_eq!(resp, back);
}

// AC21: All types are Send + Sync (R11)
#[test]
fn types_are_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Role>();
    assert_send_sync::<StopReason>();
    assert_send_sync::<Usage>();
    assert_send_sync::<Content>();
    assert_send_sync::<ImageData>();
    assert_send_sync::<ToolDefinition>();
    assert_send_sync::<Message>();
    assert_send_sync::<CompletionRequest>();
    assert_send_sync::<CompletionResponse>();
}
