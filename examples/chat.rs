use async_trait::async_trait;
use raven::*;
use std::io::{self, Write};

struct CalculatorTool;

#[async_trait]
impl Tool for CalculatorTool {
    fn name(&self) -> &str {
        "calculator"
    }
    fn description(&self) -> &str {
        "Evaluate a math expression. Supports add, subtract, multiply, divide on two numbers."
    }
    fn schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["add", "subtract", "multiply", "divide"],
                    "description": "The math operation to perform"
                },
                "a": { "type": "number", "description": "First operand" },
                "b": { "type": "number", "description": "Second operand" }
            },
            "required": ["operation", "a", "b"]
        })
    }
    async fn call(&self, args: serde_json::Value) -> Result<String, ToolError> {
        let op = args["operation"]
            .as_str()
            .ok_or(ToolError::InvalidArguments("missing operation".into()))?;
        let a = args["a"]
            .as_f64()
            .ok_or(ToolError::InvalidArguments("missing a".into()))?;
        let b = args["b"]
            .as_f64()
            .ok_or(ToolError::InvalidArguments("missing b".into()))?;

        let result = match op {
            "add" => a + b,
            "subtract" => a - b,
            "multiply" => a * b,
            "divide" => {
                if b == 0.0 {
                    return Err(ToolError::ExecutionFailed("division by zero".into()));
                }
                a / b
            }
            _ => {
                return Err(ToolError::InvalidArguments(format!(
                    "unknown operation: {}",
                    op
                )))
            }
        };

        Ok(format!("{}", result))
    }
}

fn print_message(msg: &Message) {
    for content in &msg.content {
        match content {
            Content::Text { text } => println!("\x1b[36mraven>\x1b[0m {}", text),
            Content::ToolCall {
                name, arguments, ..
            } => {
                println!("\x1b[33m[calling {}({})]\x1b[0m", name, arguments);
            }
            Content::ToolResult {
                content, is_error, ..
            } => {
                if *is_error {
                    println!("\x1b[31m[tool error: {}]\x1b[0m", content);
                } else {
                    println!("\x1b[90m[tool result: {}]\x1b[0m", content);
                }
            }
            _ => {}
        }
    }
}

#[tokio::main]
async fn main() {
    let provider: Box<dyn Provider> =
        if let Ok(base_url) = std::env::var("OPENAI_BASE_URL") {
            let api_key = std::env::var("OPENAI_API_KEY").ok();
            println!("Using OpenAI-compatible API at: {}", base_url);
            Box::new(OpenAiProvider::new(api_key, Some(base_url), None))
        } else if let Ok(api_key) = std::env::var("OPENAI_API_KEY") {
            println!("Using OpenAI API");
            Box::new(OpenAiProvider::new(Some(api_key), None, None))
        } else if let Ok(model) = std::env::var("OLLAMA_MODEL") {
            println!("Using Ollama with model: {}", model);
            Box::new(OllamaProvider::with_config(
                "http://localhost:11434",
                None,
                Some(model),
            ))
        } else if let Ok(api_key) = std::env::var("ANTHROPIC_API_KEY") {
            println!("Using Anthropic Claude");
            Box::new(AnthropicProvider::new(AnthropicConfig {
                api_key,
                base_url: "https://api.anthropic.com".into(),
                model: None,
            }))
        } else {
            eprintln!("Set one of these to run the example:");
            eprintln!();
            eprintln!("  vLLM:      OPENAI_BASE_URL=http://localhost:8000/v1 MODEL=your-model cargo run --example chat");
            eprintln!("  OpenAI:    OPENAI_API_KEY=sk-... cargo run --example chat");
            eprintln!("  Ollama:    OLLAMA_MODEL=llama3 cargo run --example chat");
            eprintln!("  Anthropic: ANTHROPIC_API_KEY=sk-ant-... cargo run --example chat");
            std::process::exit(1);
        };

    let model = std::env::var("MODEL").unwrap_or_else(|_| {
        if let Ok(m) = std::env::var("OLLAMA_MODEL") {
            m
        } else if std::env::var("OPENAI_BASE_URL").is_ok() {
            "default".into()
        } else if std::env::var("OPENAI_API_KEY").is_ok() {
            "gpt-4o".into()
        } else {
            "claude-sonnet-4-20250514".into()
        }
    });

    let mut registry = ToolRegistry::new();
    registry.register(Box::new(CalculatorTool)).unwrap();

    let mut conversation = Conversation::new(100_000);
    conversation.set_system("You are a helpful assistant. Use tools when appropriate. Be concise.");

    println!("\n\x1b[1mRaven Chat\x1b[0m — type 'quit' to exit");
    println!("Model: {}", model);
    println!("Tools: calculator\n");

    loop {
        print!("\x1b[32myou>\x1b[0m ");
        io::stdout().flush().unwrap();

        let mut input = String::new();
        io::stdin().read_line(&mut input).unwrap();
        let input = input.trim();

        if input.is_empty() {
            continue;
        }
        if input == "quit" || input == "exit" {
            break;
        }

        conversation.add_user_message(input);

        let params = AgentLoopParams {
            model: model.clone(),
            system: conversation.system().map(|s| s.to_string()),
            temperature: None,
            max_tokens: Some(4096),
            stop_sequences: None,
            max_iterations: Some(10),
        };

        let prev_len = conversation.messages().len();

        match run_agent_loop(
            provider.as_ref(),
            &registry,
            conversation.messages().to_vec(),
            params,
        )
        .await
        {
            Ok(result) => {
                for msg in &result.messages[prev_len..] {
                    print_message(msg);
                }

                for msg in result.messages[prev_len..].iter() {
                    conversation.add_message(msg.clone());
                }

                if result.iterations > 1 {
                    println!("\x1b[90m({} tool rounds)\x1b[0m", result.iterations);
                }
            }
            Err(e) => {
                eprintln!("\x1b[31mError: {}\x1b[0m", e);
            }
        }

        println!();
    }

    println!("Goodbye!");
}
