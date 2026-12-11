use async_trait::async_trait;
use futures::stream::BoxStream;

use crate::types::{CompletionRequest, CompletionResponse, Message, StopReason, Usage};

#[derive(Debug, Clone)]
pub enum StreamEvent {
    TextDelta {
        text: String,
    },
    ToolCallStart {
        id: String,
        name: String,
    },
    ToolCallDelta {
        id: String,
        arguments_delta: String,
    },
    ToolCallEnd {
        id: String,
    },
    Done {
        usage: Usage,
        stop_reason: StopReason,
    },
}

#[derive(Debug, thiserror::Error)]
pub enum ProviderError {
    #[error("HTTP error: {source}")]
    Http { source: reqwest::Error },
    #[error("API error (status {status}): {message}")]
    Api { status: u16, message: String },
    #[error("Serialization error: {source}")]
    Serialization { source: serde_json::Error },
    #[error("Stream closed unexpectedly")]
    StreamClosed,
    #[error("{message}")]
    Other { message: String },
}

#[async_trait]
pub trait Provider: Send + Sync {
    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionResponse, ProviderError>;

    fn stream(
        &self,
        request: CompletionRequest,
    ) -> BoxStream<'_, Result<StreamEvent, ProviderError>>;
}

pub struct MockProvider;

impl MockProvider {
    pub fn new() -> Self {
        Self
    }
}

impl Default for MockProvider {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Provider for MockProvider {
    async fn complete(
        &self,
        _request: CompletionRequest,
    ) -> Result<CompletionResponse, ProviderError> {
        Ok(CompletionResponse {
            message: Message::assistant("mock response"),
            model: "mock-model".into(),
            usage: Usage {
                input_tokens: 10,
                output_tokens: 5,
            },
            stop_reason: StopReason::EndTurn,
        })
    }

    fn stream(
        &self,
        _request: CompletionRequest,
    ) -> BoxStream<'_, Result<StreamEvent, ProviderError>> {
        let events = vec![
            Ok(StreamEvent::TextDelta {
                text: "mock ".into(),
            }),
            Ok(StreamEvent::TextDelta {
                text: "response".into(),
            }),
            Ok(StreamEvent::Done {
                usage: Usage {
                    input_tokens: 10,
                    output_tokens: 5,
                },
                stop_reason: StopReason::EndTurn,
            }),
        ];
        Box::pin(futures::stream::iter(events))
    }
}
