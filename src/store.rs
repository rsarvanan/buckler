use async_trait::async_trait;
use std::collections::HashMap;
use tokio::sync::RwLock;

use crate::conversation::Conversation;

#[derive(Debug)]
pub enum StoreError {
    Serialization { message: String },
    Other { message: String },
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StoreError::Serialization { message } => write!(f, "serialization error: {}", message),
            StoreError::Other { message } => write!(f, "{}", message),
        }
    }
}

impl std::error::Error for StoreError {}

#[async_trait]
pub trait Store: Send + Sync {
    async fn save(&self, id: &str, conversation: &Conversation) -> Result<(), StoreError>;
    async fn load(&self, id: &str) -> Result<Option<Conversation>, StoreError>;
    async fn list(&self) -> Result<Vec<String>, StoreError>;
    async fn delete(&self, id: &str) -> Result<bool, StoreError>;
}

pub struct InMemoryStore {
    data: RwLock<HashMap<String, String>>,
}

impl InMemoryStore {
    pub fn new() -> Self {
        Self {
            data: RwLock::new(HashMap::new()),
        }
    }
}

impl Default for InMemoryStore {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Store for InMemoryStore {
    async fn save(&self, id: &str, conversation: &Conversation) -> Result<(), StoreError> {
        let json = serde_json::to_string(conversation).map_err(|e| StoreError::Serialization {
            message: e.to_string(),
        })?;
        let mut data = self.data.write().await;
        data.insert(id.to_string(), json);
        Ok(())
    }

    async fn load(&self, id: &str) -> Result<Option<Conversation>, StoreError> {
        let data = self.data.read().await;
        match data.get(id) {
            Some(json) => {
                let conv = serde_json::from_str(json).map_err(|e| StoreError::Serialization {
                    message: e.to_string(),
                })?;
                Ok(Some(conv))
            }
            None => Ok(None),
        }
    }

    async fn list(&self) -> Result<Vec<String>, StoreError> {
        let data = self.data.read().await;
        Ok(data.keys().cloned().collect())
    }

    async fn delete(&self, id: &str) -> Result<bool, StoreError> {
        let mut data = self.data.write().await;
        Ok(data.remove(id).is_some())
    }
}
