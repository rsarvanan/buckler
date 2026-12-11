use serde::{Deserialize, Serialize};

use crate::types::{CompletionRequest, Content, Message, ToolDefinition};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Conversation {
    messages: Vec<Message>,
    system_prompt: Option<String>,
    max_tokens: usize,
}

impl Conversation {
    pub fn new(max_tokens: usize) -> Self {
        Self {
            messages: Vec::new(),
            system_prompt: None,
            max_tokens,
        }
    }

    pub fn set_system(&mut self, prompt: &str) {
        self.system_prompt = Some(prompt.to_string());
    }

    pub fn system(&self) -> Option<&str> {
        self.system_prompt.as_deref()
    }

    pub fn add_user_message(&mut self, text: &str) {
        self.messages.push(Message::user(text));
    }

    pub fn add_assistant_message(&mut self, text: &str) {
        self.messages.push(Message::assistant(text));
    }

    pub fn add_message(&mut self, message: Message) {
        self.messages.push(message);
    }

    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    pub fn clear(&mut self) {
        self.messages.clear();
    }

    pub fn estimate_tokens(&self) -> usize {
        let system_tokens = self
            .system_prompt
            .as_ref()
            .map(|s| s.len() / 4 + 1)
            .unwrap_or(0);
        let message_tokens: usize = self
            .messages
            .iter()
            .map(Self::estimate_message_tokens)
            .sum();
        system_tokens + message_tokens
    }

    pub fn estimate_message_tokens(message: &Message) -> usize {
        let content_len: usize = message
            .content
            .iter()
            .map(|c| match c {
                Content::Text { text } => text.len(),
                Content::ToolCall {
                    id,
                    name,
                    arguments,
                } => id.len() + name.len() + arguments.to_string().len(),
                Content::ToolResult {
                    id,
                    content,
                    is_error: _,
                } => id.len() + content.len(),
                Content::Image { .. } => 100,
            })
            .sum();
        content_len / 4 + 1
    }

    pub fn truncate(&mut self) {
        while self.estimate_tokens() > self.max_tokens && !self.messages.is_empty() {
            self.messages.remove(0);
        }
    }

    pub fn to_completion_request(
        &self,
        model: &str,
        tools: Vec<ToolDefinition>,
    ) -> CompletionRequest {
        CompletionRequest {
            model: model.to_string(),
            messages: self.messages.clone(),
            system: self.system_prompt.clone(),
            tools,
            temperature: None,
            max_tokens: None,
            stop_sequences: None,
        }
    }
}
