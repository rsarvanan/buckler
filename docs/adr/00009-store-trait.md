---
id: ADR-00009
description: An async Store trait for persisting and loading Conversation state, with an InMemoryStore default implementation
authors: [rsarvanan]
superseded_by:
updated: 2026-12-11
tags: [store, persistence, memory]
---
# Store Trait

#spec

## Problem
---
- Conversation state lives only in memory. There is no way to save, load, or manage conversations across sessions.

## Context
---
- Raven's Conversation struct (ADR-00008) is serializable but has no I/O.
- The Store trait decouples persistence from conversation logic so backends (file, SQLite) can be swapped.
- InMemoryStore is the default for testing and simple use cases.

## Design Decisions
---
1. Async or sync?
	- Async. File I/O and databases need async. InMemoryStore wraps sync ops.
	- Trade-off: async overhead for in-memory. Negligible.
2. What is persisted?
	- Full Conversation serialized as JSON. Load deserializes.
	- Trade-off: no incremental updates. Acceptable.
3. ID format?
	- Plain String. Callers choose the format. Store doesn't validate.
	- Trade-off: no uniqueness enforcement beyond key collision.

## Types
---
```rust
#[async_trait]
pub trait Store: Send + Sync {
    async fn save(&self, id: &str, conversation: &Conversation) -> Result<(), StoreError>;
    async fn load(&self, id: &str) -> Result<Option<Conversation>, StoreError>;
    async fn list(&self) -> Result<Vec<String>, StoreError>;
    async fn delete(&self, id: &str) -> Result<bool, StoreError>;
}

pub enum StoreError {
    Serialization { message: String },
    Other { message: String },
}

pub struct InMemoryStore {
    data: RwLock<HashMap<String, String>>,
}
```

## Edge Cases
---
- Load nonexistent ID returns Ok(None)
- Delete nonexistent ID returns Ok(false)
- Save overwrites existing conversation with same ID
- List on empty store returns empty Vec

## Acceptance Criteria
---
- [x] Store async trait with save, load, list, delete
- [x] StoreError enum
- [x] InMemoryStore implements Store
- [x] Save + load round-trip
- [x] Load nonexistent returns None
- [x] List returns all IDs
- [x] Delete existing/nonexistent
- [x] Save overwrites
- [x] Object-safe (Box<dyn Store>)
- [x] Send + Sync
- [x] 10 tests

## Out of Scope
---
- File-based store
- SQLite store
- Encryption or access control

## Assumptions
---
- JSON serialization for all backends
- RwLock for InMemoryStore allows concurrent reads
