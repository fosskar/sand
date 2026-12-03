//! Shared JSON wire payloads between `sand serve` and `RemoteBackend`.

use std::collections::HashMap;

use chrono::{TimeZone, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::item::{ConflictInfo, Item, SearchResult};
use crate::{ListScope, StoreScope};

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct HealthResponse {
    pub status: String,
    pub version: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct StoreReq {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    pub content: String,
    pub scope: StoreScope,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replace_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created_at: Option<i64>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct StoreResp {
    pub id: String,
    pub scope: StoreScope,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub potential_conflicts: Vec<ConflictInfo>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replaced_id: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct RecallReq {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    pub query: String,
    pub limit: usize,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct WireSearchResult {
    pub id: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relevant_excerpt: Option<String>,
    pub similarity: f32,
    pub created_at: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
}

impl From<&SearchResult> for WireSearchResult {
    fn from(r: &SearchResult) -> Self {
        Self {
            id: r.id.clone(),
            content: r.content.clone(),
            relevant_excerpt: r.relevant_excerpt.clone(),
            similarity: r.similarity,
            created_at: r.created_at.timestamp(),
            project_id: r.project_id.clone(),
        }
    }
}

impl WireSearchResult {
    pub fn into_search_result(self) -> SearchResult {
        let created_at = Utc
            .timestamp_opt(self.created_at, 0)
            .single()
            .unwrap_or_else(Utc::now);
        SearchResult {
            id: self.id,
            content: self.content,
            relevant_excerpt: self.relevant_excerpt,
            similarity: self.similarity,
            created_at,
            project_id: self.project_id,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct RecallResp {
    pub results: Vec<WireSearchResult>,
    #[serde(default)]
    pub graph_expanded: Vec<Value>,
    #[serde(default)]
    pub suggested: Vec<Value>,
    #[serde(default)]
    pub raw_similarities: HashMap<String, f32>,
    #[serde(default)]
    pub related_ids: HashMap<String, Vec<String>>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct ListReq {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    pub limit: usize,
    pub scope: ListScope,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct WireItem {
    pub id: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    #[serde(default)]
    pub is_chunked: bool,
    pub created_at: i64,
}

impl From<&Item> for WireItem {
    fn from(item: &Item) -> Self {
        Self {
            id: item.id.clone(),
            content: item.content.clone(),
            project_id: item.project_id.clone(),
            is_chunked: item.is_chunked,
            created_at: item.created_at.timestamp(),
        }
    }
}

impl WireItem {
    pub fn into_item(self) -> Item {
        let created_at = Utc
            .timestamp_opt(self.created_at, 0)
            .single()
            .unwrap_or_else(Utc::now);
        Item {
            id: self.id,
            content: self.content,
            embedding: Vec::new(),
            project_id: self.project_id,
            is_chunked: self.is_chunked,
            created_at,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct ListResp {
    pub items: Vec<WireItem>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct ForgetReq {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    pub id: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct ForgetResp {
    pub deleted: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct ErrorResp {
    pub code: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
}
