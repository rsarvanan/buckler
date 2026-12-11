use async_trait::async_trait;
use futures::stream::BoxStream;
use futures::StreamExt;

use crate::provider::{Provider, ProviderError, StreamEvent};
use crate::providers::openai_compat;
use crate::types::CompletionRequest;
use crate::types::CompletionResponse;

pub struct OllamaProvider {
    client: reqwest::Client,
    base_url: String,
    api_key: Option<String>,
    default_model: Option<String>,
}

impl OllamaProvider {
    pub fn new() -> Self {
        Self::with_base_url("http://localhost:11434")
    }

    pub fn with_base_url(base_url: &str) -> Self {
        Self {
            client: reqwest::Client::new(),
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key: None,
            default_model: None,
        }
    }

    pub fn with_config(
        base_url: &str,
        api_key: Option<String>,
        default_model: Option<String>,
    ) -> Self {
        Self {
            client: reqwest::Client::new(),
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key,
            default_model,
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn build_request(&self, body: serde_json::Value) -> reqwest::RequestBuilder {
        let url = format!("{}/v1/chat/completions", self.base_url);
        let mut builder = self.client.post(&url).json(&body);
        if let Some(key) = &self.api_key {
            builder = builder.header("Authorization", format!("Bearer {}", key));
        }
        builder
    }

    fn effective_model<'a>(&'a self, request_model: &'a str) -> &'a str {
        if request_model.is_empty() {
            self.default_model.as_deref().unwrap_or("llama3")
        } else {
            request_model
        }
    }
}

impl Default for OllamaProvider {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Provider for OllamaProvider {
    async fn complete(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionResponse, ProviderError> {
        let model = self.effective_model(&request.model).to_string();
        let body = openai_compat::to_openai_request(&request, &model, false);
        let response = self
            .build_request(body)
            .send()
            .await
            .map_err(|e| ProviderError::Http { source: e })?;

        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            return Err(ProviderError::Api {
                status: status.as_u16(),
                message: text,
            });
        }

        let json: serde_json::Value = response
            .json()
            .await
            .map_err(|e| ProviderError::Http { source: e })?;

        openai_compat::from_openai_response(json, &model)
    }

    fn stream(
        &self,
        request: CompletionRequest,
    ) -> BoxStream<'_, Result<StreamEvent, ProviderError>> {
        let model = self.effective_model(&request.model).to_string();
        let body = openai_compat::to_openai_request(&request, &model, true);
        let req = self.build_request(body);

        let stream = async_stream::stream! {
            let response = match req.send().await {
                Ok(r) => r,
                Err(e) => {
                    yield Err(ProviderError::Http { source: e });
                    return;
                }
            };

            let status = response.status();
            if !status.is_success() {
                let text = response.text().await.unwrap_or_default();
                yield Err(ProviderError::Api {
                    status: status.as_u16(),
                    message: text,
                });
                return;
            }

            let mut byte_stream = response.bytes_stream();
            let mut buffer = String::new();

            while let Some(chunk_result) = byte_stream.next().await {
                let chunk = match chunk_result {
                    Ok(c) => c,
                    Err(e) => {
                        yield Err(ProviderError::Http { source: e });
                        return;
                    }
                };

                buffer.push_str(&String::from_utf8_lossy(&chunk));

                while let Some(line_end) = buffer.find('\n') {
                    let line = buffer[..line_end].trim().to_string();
                    buffer = buffer[line_end + 1..].to_string();

                    if line.is_empty() || line.starts_with(':') {
                        continue;
                    }

                    if let Some(data) = line.strip_prefix("data: ") {
                        if data.trim() == "[DONE]" {
                            return;
                        }
                        if let Ok(json) = serde_json::from_str::<serde_json::Value>(data) {
                            match openai_compat::from_openai_stream_chunk(json) {
                                Ok(Some(event)) => yield Ok(event),
                                Ok(None) => {}
                                Err(e) => yield Err(e),
                            }
                        }
                    }
                }
            }
        };

        Box::pin(stream)
    }
}
