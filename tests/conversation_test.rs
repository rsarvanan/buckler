use raven::conversation::Conversation;
use raven::types::*;

// AC1: new() creates empty conversation with max_tokens
#[test]
fn new_conversation_is_empty() {
    let conv = Conversation::new(4096);
    assert!(conv.messages().is_empty());
    assert!(conv.system().is_none());
}

// AC2: set_system() and system()
#[test]
fn set_and_get_system_prompt() {
    let mut conv = Conversation::new(4096);
    conv.set_system("You are helpful.");
    assert_eq!(conv.system(), Some("You are helpful."));
}

// AC3: add_user_message()
#[test]
fn add_user_message() {
    let mut conv = Conversation::new(4096);
    conv.add_user_message("hello");
    assert_eq!(conv.messages().len(), 1);
    assert_eq!(conv.messages()[0].role, Role::User);
}

// AC4: add_assistant_message()
#[test]
fn add_assistant_message() {
    let mut conv = Conversation::new(4096);
    conv.add_assistant_message("hi there");
    assert_eq!(conv.messages().len(), 1);
    assert_eq!(conv.messages()[0].role, Role::Assistant);
}

// AC5: add_message() adds arbitrary message
#[test]
fn add_arbitrary_message() {
    let mut conv = Conversation::new(4096);
    let msg = Message {
        role: Role::Tool,
        content: vec![Content::ToolResult {
            id: "c1".into(),
            content: "result".into(),
            is_error: false,
        }],
    };
    conv.add_message(msg);
    assert_eq!(conv.messages().len(), 1);
    assert_eq!(conv.messages()[0].role, Role::Tool);
}

// AC6: messages() returns current messages
#[test]
fn messages_returns_all() {
    let mut conv = Conversation::new(4096);
    conv.add_user_message("one");
    conv.add_assistant_message("two");
    conv.add_user_message("three");
    assert_eq!(conv.messages().len(), 3);
}

// AC7: clear() removes messages, keeps system prompt
#[test]
fn clear_keeps_system_prompt() {
    let mut conv = Conversation::new(4096);
    conv.set_system("system");
    conv.add_user_message("hello");
    conv.add_assistant_message("hi");
    conv.clear();
    assert!(conv.messages().is_empty());
    assert_eq!(conv.system(), Some("system"));
}

// AC8: estimate_tokens() returns character-based estimate
#[test]
fn estimate_tokens_basic() {
    let mut conv = Conversation::new(4096);
    conv.add_user_message("hello world"); // 11 chars -> ~2-3 tokens
    let tokens = conv.estimate_tokens();
    assert!(tokens > 0);
}

// AC8: estimate_tokens() includes system prompt
#[test]
fn estimate_tokens_includes_system() {
    let mut conv = Conversation::new(4096);
    conv.set_system("You are a helpful assistant."); // 28 chars
    let tokens = conv.estimate_tokens();
    assert!(tokens > 0);
}

// AC8: estimate_tokens() on empty returns 0
#[test]
fn estimate_tokens_empty() {
    let conv = Conversation::new(4096);
    assert_eq!(conv.estimate_tokens(), 0);
}

// AC9: estimate_message_tokens() per message
#[test]
fn estimate_message_tokens() {
    let msg = Message::user("hello world"); // 11 chars
    let tokens = Conversation::estimate_message_tokens(&msg);
    assert!(tokens > 0);
    assert_eq!(tokens, 11 / 4 + 1); // rough: len/4 rounded up or similar
}

// AC10: truncate() removes oldest messages until under max_tokens
#[test]
fn truncate_removes_oldest() {
    let mut conv = Conversation::new(10); // very small window
    conv.add_user_message("this is a long message that exceeds the token limit");
    conv.add_assistant_message("short");
    let before = conv.messages().len();
    conv.truncate();
    assert!(conv.messages().len() <= before);
    assert!(conv.estimate_tokens() <= 10);
}

// AC10: truncate on conversation under limit is no-op
#[test]
fn truncate_noop_when_under_limit() {
    let mut conv = Conversation::new(99999);
    conv.add_user_message("hi");
    conv.truncate();
    assert_eq!(conv.messages().len(), 1);
}

// AC11: truncate preserves system prompt
#[test]
fn truncate_preserves_system() {
    let mut conv = Conversation::new(5);
    conv.set_system("system prompt");
    conv.add_user_message("long message that should be truncated away completely");
    conv.truncate();
    assert_eq!(conv.system(), Some("system prompt"));
}

// AC12: to_completion_request() builds correct request
#[test]
fn to_completion_request_basic() {
    let mut conv = Conversation::new(4096);
    conv.set_system("be concise");
    conv.add_user_message("hello");
    let req = conv.to_completion_request("test-model", vec![]);
    assert_eq!(req.model, "test-model");
    assert_eq!(req.system, Some("be concise".into()));
    assert_eq!(req.messages.len(), 1);
    assert!(req.tools.is_empty());
}

// AC12: to_completion_request without system prompt
#[test]
fn to_completion_request_no_system() {
    let mut conv = Conversation::new(4096);
    conv.add_user_message("hello");
    let req = conv.to_completion_request("model", vec![]);
    assert!(req.system.is_none());
}

// AC12: to_completion_request with tools
#[test]
fn to_completion_request_with_tools() {
    let mut conv = Conversation::new(4096);
    conv.add_user_message("hello");
    let tools = vec![ToolDefinition {
        name: "search".into(),
        description: "search the web".into(),
        input_schema: serde_json::json!({"type": "object"}),
    }];
    let req = conv.to_completion_request("model", tools);
    assert_eq!(req.tools.len(), 1);
}

// AC13: Conversation serializes/deserializes
#[test]
fn conversation_serde_round_trip() {
    let mut conv = Conversation::new(4096);
    conv.set_system("system");
    conv.add_user_message("hello");
    conv.add_assistant_message("hi");
    let json = serde_json::to_string(&conv).unwrap();
    let back: Conversation = serde_json::from_str(&json).unwrap();
    assert_eq!(back.messages().len(), 2);
    assert_eq!(back.system(), Some("system"));
}

// AC14: All types Send + Sync
#[test]
fn conversation_is_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Conversation>();
}
