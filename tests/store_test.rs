use raven::conversation::Conversation;
use raven::store::{InMemoryStore, Store, StoreError};

// AC3: InMemoryStore implements Store
// AC4: Save + load round-trip
#[tokio::test]
async fn save_and_load_round_trip() {
    let store = InMemoryStore::new();
    let mut conv = Conversation::new(4096);
    conv.set_system("system prompt");
    conv.add_user_message("hello");
    conv.add_assistant_message("hi there");

    store.save("conv-1", &conv).await.unwrap();
    let loaded = store.load("conv-1").await.unwrap().unwrap();
    assert_eq!(loaded.messages().len(), 2);
    assert_eq!(loaded.system(), Some("system prompt"));
}

// AC5: Load nonexistent returns None
#[tokio::test]
async fn load_nonexistent_returns_none() {
    let store = InMemoryStore::new();
    let result = store.load("nonexistent").await.unwrap();
    assert!(result.is_none());
}

// AC6: List returns all IDs
#[tokio::test]
async fn list_returns_all_ids() {
    let store = InMemoryStore::new();
    let conv = Conversation::new(4096);
    store.save("a", &conv).await.unwrap();
    store.save("b", &conv).await.unwrap();
    store.save("c", &conv).await.unwrap();

    let mut ids = store.list().await.unwrap();
    ids.sort();
    assert_eq!(ids, vec!["a", "b", "c"]);
}

// AC6: List on empty store
#[tokio::test]
async fn list_empty_store() {
    let store = InMemoryStore::new();
    let ids = store.list().await.unwrap();
    assert!(ids.is_empty());
}

// AC7: Delete existing returns true
#[tokio::test]
async fn delete_existing_returns_true() {
    let store = InMemoryStore::new();
    let conv = Conversation::new(4096);
    store.save("conv-1", &conv).await.unwrap();
    let deleted = store.delete("conv-1").await.unwrap();
    assert!(deleted);
    assert!(store.load("conv-1").await.unwrap().is_none());
}

// AC7: Delete nonexistent returns false
#[tokio::test]
async fn delete_nonexistent_returns_false() {
    let store = InMemoryStore::new();
    let deleted = store.delete("nonexistent").await.unwrap();
    assert!(!deleted);
}

// AC8: Save overwrites existing
#[tokio::test]
async fn save_overwrites_existing() {
    let store = InMemoryStore::new();
    let mut conv1 = Conversation::new(4096);
    conv1.add_user_message("first");
    store.save("conv-1", &conv1).await.unwrap();

    let mut conv2 = Conversation::new(4096);
    conv2.add_user_message("second");
    store.save("conv-1", &conv2).await.unwrap();

    let loaded = store.load("conv-1").await.unwrap().unwrap();
    assert_eq!(loaded.messages().len(), 1);
    if let raven::types::Content::Text { text } = &loaded.messages()[0].content[0] {
        assert_eq!(text, "second");
    } else {
        panic!("expected text content");
    }
}

// AC9: Store is object-safe
#[tokio::test]
async fn store_is_object_safe() {
    let store: Box<dyn Store> = Box::new(InMemoryStore::new());
    let conv = Conversation::new(4096);
    store.save("test", &conv).await.unwrap();
    let loaded = store.load("test").await.unwrap();
    assert!(loaded.is_some());
}

// AC10: All types Send + Sync
#[test]
fn store_types_are_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<InMemoryStore>();
    assert_send_sync::<StoreError>();
}

// AC2: StoreError variants
#[test]
fn store_error_variants() {
    let _ = StoreError::Serialization {
        message: "failed".into(),
    };
    let _ = StoreError::Other {
        message: "unknown".into(),
    };
}
