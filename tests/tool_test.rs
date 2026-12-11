use async_trait::async_trait;
use raven::tool::*;

// --- Example tools for testing ---

struct AddTool;

#[async_trait]
impl Tool for AddTool {
    fn name(&self) -> &str {
        "add"
    }
    fn description(&self) -> &str {
        "Add two numbers"
    }
    fn schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "a": {"type": "number"},
                "b": {"type": "number"}
            },
            "required": ["a", "b"]
        })
    }
    async fn call(&self, args: serde_json::Value) -> Result<String, ToolError> {
        let a = args["a"]
            .as_f64()
            .ok_or(ToolError::InvalidArguments("missing a".into()))?;
        let b = args["b"]
            .as_f64()
            .ok_or(ToolError::InvalidArguments("missing b".into()))?;
        Ok(format!("{}", a + b))
    }
}

struct FailTool;

#[async_trait]
impl Tool for FailTool {
    fn name(&self) -> &str {
        "fail"
    }
    fn description(&self) -> &str {
        "Always fails"
    }
    fn schema(&self) -> serde_json::Value {
        serde_json::json!({"type": "object"})
    }
    async fn call(&self, _args: serde_json::Value) -> Result<String, ToolError> {
        Err(ToolError::ExecutionFailed("intentional failure".into()))
    }
}

struct GreetTool;

#[async_trait]
impl Tool for GreetTool {
    fn name(&self) -> &str {
        "greet"
    }
    fn description(&self) -> &str {
        "Greet someone by name"
    }
    fn schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"}
            },
            "required": ["name"]
        })
    }
    async fn call(&self, args: serde_json::Value) -> Result<String, ToolError> {
        let name = args["name"]
            .as_str()
            .ok_or(ToolError::InvalidArguments("missing name".into()))?;
        Ok(format!("Hello, {}!", name))
    }
}

// --- AC1: Tool trait compiles with async_trait, is object-safe (R1) ---
#[test]
fn tool_is_object_safe() {
    let _: Box<dyn Tool> = Box::new(AddTool);
}

// --- AC2: Tool trait has name(), description(), schema(), call() (R1) ---
#[test]
fn tool_has_required_methods() {
    let tool = AddTool;
    assert_eq!(tool.name(), "add");
    assert_eq!(tool.description(), "Add two numbers");
    let schema = tool.schema();
    assert_eq!(schema["type"], "object");
    assert!(schema["properties"]["a"].is_object());
}

// --- AC3: ToolError has InvalidArguments, ExecutionFailed, Other (R2) ---
#[test]
fn tool_error_variants_exist() {
    let _ = ToolError::InvalidArguments("bad args".into());
    let _ = ToolError::ExecutionFailed("failed".into());
    let _ = ToolError::Other("other".into());
}

// --- AC4: ToolError implements std::error::Error and Display (R2) ---
#[test]
fn tool_error_is_error_and_display() {
    let err = ToolError::InvalidArguments("missing field".into());
    let _: &dyn std::error::Error = &err;
    let display = format!("{}", err);
    assert!(display.contains("missing field"));
}

// --- AC5: ToolRegistry::new() creates an empty registry (R3) ---
#[test]
fn registry_new_is_empty() {
    let registry = ToolRegistry::new();
    assert!(registry.list_definitions().is_empty());
}

// --- AC6: ToolRegistry::register() stores a tool by name (R4) ---
#[test]
fn registry_register_stores_tool() {
    let mut registry = ToolRegistry::new();
    registry.register(Box::new(AddTool)).unwrap();
    assert!(registry.get("add").is_some());
}

// --- AC7: ToolRegistry::register() returns error on duplicate name (R8) ---
#[test]
fn registry_register_duplicate_errors() {
    let mut registry = ToolRegistry::new();
    registry.register(Box::new(AddTool)).unwrap();
    let result = registry.register(Box::new(AddTool));
    match result {
        Err(ToolError::Other(msg)) => {
            assert!(msg.contains("duplicate"), "expected 'duplicate' in: {msg}")
        }
        other => panic!("expected ToolError::Other with 'duplicate', got: {other:?}"),
    }
}

// --- AC8: ToolRegistry::get() returns a reference to a registered tool (R3) ---
#[test]
fn registry_get_returns_tool() {
    let mut registry = ToolRegistry::new();
    registry.register(Box::new(AddTool)).unwrap();
    let tool = registry.get("add").unwrap();
    assert_eq!(tool.name(), "add");
    assert_eq!(tool.description(), "Add two numbers");
}

// --- AC9: ToolRegistry::get() returns None for unknown name (R3) ---
#[test]
fn registry_get_unknown_returns_none() {
    let registry = ToolRegistry::new();
    assert!(registry.get("nonexistent").is_none());
}

// --- AC10: ToolRegistry::dispatch() calls the tool and returns its result (R5) ---
#[tokio::test]
async fn registry_dispatch_calls_tool() {
    let mut registry = ToolRegistry::new();
    registry.register(Box::new(AddTool)).unwrap();
    let result = registry
        .dispatch("add", serde_json::json!({"a": 2, "b": 3}))
        .await
        .unwrap();
    assert_eq!(result, "5");
}

// --- AC10: dispatch with tool that returns error (R5) ---
#[tokio::test]
async fn registry_dispatch_tool_error() {
    let mut registry = ToolRegistry::new();
    registry.register(Box::new(FailTool)).unwrap();
    let result = registry.dispatch("fail", serde_json::json!({})).await;
    assert!(result.is_err());
    if let Err(ToolError::ExecutionFailed(msg)) = result {
        assert_eq!(msg, "intentional failure");
    } else {
        panic!("expected ExecutionFailed");
    }
}

// --- AC10: dispatch with invalid arguments (R5) ---
#[tokio::test]
async fn registry_dispatch_invalid_args() {
    let mut registry = ToolRegistry::new();
    registry.register(Box::new(AddTool)).unwrap();
    let result = registry.dispatch("add", serde_json::json!({"a": 2})).await;
    assert!(result.is_err());
    assert!(matches!(result, Err(ToolError::InvalidArguments(_))));
}

// --- AC11: ToolRegistry::dispatch() returns error for unknown name (R9) ---
#[tokio::test]
async fn registry_dispatch_unknown_tool() {
    let registry = ToolRegistry::new();
    let result = registry
        .dispatch("nonexistent", serde_json::json!({}))
        .await;
    match result {
        Err(ToolError::Other(msg)) => assert!(
            msg.contains("unknown tool"),
            "expected 'unknown tool' in: {msg}"
        ),
        other => panic!("expected ToolError::Other with 'unknown tool', got: {other:?}"),
    }
}

// --- AC12: list_definitions() returns ToolDefinition for each tool (R6) ---
#[test]
fn registry_list_definitions() {
    let mut registry = ToolRegistry::new();
    registry.register(Box::new(AddTool)).unwrap();
    registry.register(Box::new(GreetTool)).unwrap();
    let defs = registry.list_definitions();
    assert_eq!(defs.len(), 2);
    let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
    assert!(names.contains(&"add"));
    assert!(names.contains(&"greet"));
}

// --- AC12: list_definitions entries have correct fields (R6) ---
#[test]
fn registry_list_definitions_fields() {
    let mut registry = ToolRegistry::new();
    registry.register(Box::new(AddTool)).unwrap();
    let defs = registry.list_definitions();
    let def = &defs[0];
    assert_eq!(def.name, "add");
    assert_eq!(def.description, "Add two numbers");
    assert_eq!(def.input_schema["type"], "object");
}

// --- AC13: list_definitions() on empty registry returns empty vec (R6) ---
#[test]
fn registry_list_definitions_empty() {
    let registry = ToolRegistry::new();
    assert!(registry.list_definitions().is_empty());
}

// --- AC14: Schema generation via schemars works (R7) ---
#[test]
fn schema_generation_with_schemars() {
    use schemars::JsonSchema;
    use serde::Deserialize;

    #[derive(Deserialize, JsonSchema)]
    #[allow(dead_code)]
    struct SearchInput {
        query: String,
        max_results: Option<u32>,
    }

    let schema = schemars::schema_for!(SearchInput);
    let schema_value = serde_json::to_value(schema).unwrap();
    assert_eq!(schema_value["type"], "object");
    assert!(schema_value["properties"]["query"].is_object());
    assert!(schema_value["properties"]["max_results"].is_object());
}

// --- AC15: All types are Send + Sync (R10) ---
#[test]
fn tool_types_are_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ToolError>();
    assert_send_sync::<ToolRegistry>();
    assert_send_sync::<Box<dyn Tool>>();
}

// --- Multiple tools dispatched sequentially ---
#[tokio::test]
async fn registry_dispatch_multiple_tools() {
    let mut registry = ToolRegistry::new();
    registry.register(Box::new(AddTool)).unwrap();
    registry.register(Box::new(GreetTool)).unwrap();

    let r1 = registry
        .dispatch("add", serde_json::json!({"a": 10, "b": 20}))
        .await
        .unwrap();
    assert_eq!(r1, "30");

    let r2 = registry
        .dispatch("greet", serde_json::json!({"name": "Raven"}))
        .await
        .unwrap();
    assert_eq!(r2, "Hello, Raven!");
}
