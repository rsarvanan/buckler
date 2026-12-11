use async_trait::async_trait;
use raven::*;

struct CalculatorTool;

#[async_trait]
impl Tool for CalculatorTool {
    fn name(&self) -> &str { "calculator" }
    fn description(&self) -> &str { "Evaluate a math expression. Supports add, subtract, multiply, divide." }
    fn schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "operation": { "type": "string", "enum": ["add", "subtract", "multiply", "divide"] },
                "a": { "type": "number" },
                "b": { "type": "number" }
            },
            "required": ["operation", "a", "b"]
        })
    }
    async fn call(&self, args: serde_json::Value) -> Result<String, ToolError> {
        let op = args["operation"].as_str().ok_or(ToolError::InvalidArguments("missing operation".into()))?;
        let a = args["a"].as_f64().ok_or(ToolError::InvalidArguments("missing a".into()))?;
        let b = args["b"].as_f64().ok_or(ToolError::InvalidArguments("missing b".into()))?;
        let result = match op {
            "add" => a + b,
            "subtract" => a - b,
            "multiply" => a * b,
            "divide" => if b == 0.0 { return Err(ToolError::ExecutionFailed("division by zero".into())); } else { a / b },
            _ => return Err(ToolError::InvalidArguments(format!("unknown: {}", op))),
        };
        Ok(format!("{}", result))
    }
}

#[tokio::main]
async fn main() {
    let base_url = std::env::var("OPENAI_BASE_URL").expect("Set OPENAI_BASE_URL");
    let api_key = std::env::var("OPENAI_API_KEY").ok();
    let model = std::env::var("MODEL").unwrap_or_else(|_| "claude-opus-5-5".into());

    let provider = OpenAiProvider::new(api_key, Some(base_url), None);

    let mut registry = ToolRegistry::new();
    registry.register(Box::new(CalculatorTool)).unwrap();

    let messages = vec![Message::user("What is 42 * 17 + 3? Use the calculator tool.")];

    let params = AgentLoopParams {
        model,
        system: Some("You are a helpful assistant. Use the calculator tool for math. Be concise.".into()),
        temperature: None,
        max_tokens: Some(4096),
        stop_sequences: None,
        max_iterations: Some(10),
    };

    println!("Running agent loop...\n");

    match run_agent_loop(&provider, &registry, messages, params).await {
        Ok(result) => {
            println!("Completed in {} iteration(s)\n", result.iterations);
            for msg in &result.messages {
                match msg.role {
                    Role::User => {
                        for c in &msg.content {
                            match c {
                                Content::Text { text } => println!("User: {}", text),
                                Content::ToolResult { content, is_error, .. } => {
                                    if *is_error {
                                        println!("Tool error: {}", content);
                                    } else {
                                        println!("Tool result: {}", content);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    Role::Assistant => {
                        for c in &msg.content {
                            match c {
                                Content::Text { text } => println!("Assistant: {}", text),
                                Content::ToolCall { name, arguments, .. } => {
                                    println!("Tool call: {}({})", name, arguments);
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        Err(e) => eprintln!("Error: {}", e),
    }
}
