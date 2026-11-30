//! MCP Server implementation (synchronous JSON-RPC 2.0 over stdio).

use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::io::{self, BufRead, Read, Write};
use std::sync::Mutex;

use crate::backend::Backend;
use crate::embedder::EmbeddingModel;

use super::protocol::{
    CallToolParams, INVALID_PARAMS, INVALID_REQUEST, InitializeResult, ListToolsResult,
    MCP_VERSION, METHOD_NOT_FOUND, PARSE_ERROR, Request, Response, ServerCapabilities, ServerInfo,
    ToolsCapability,
};
use super::tools::{execute_tool, get_tools};

/// Rate limiter state, protected by a mutex to avoid race conditions
/// between window reset and count increment.
pub struct RateLimitState {
    pub window_start_ms: u64,
    pub count: u64,
}

/// Server context holding shared resources.
pub struct ServerContext<B> {
    /// Store the tools act on
    pub backend: B,
    /// Rate limiter state
    pub rate_limit: Mutex<RateLimitState>,
}

/// Run the MCP server on stdio.
pub fn run<B: Backend>(backend: B) -> Result<()> {
    let ctx = ServerContext {
        backend,
        rate_limit: Mutex::new(RateLimitState {
            window_start_ms: 0,
            count: 0,
        }),
    };

    {
        let stdin = io::stdin();
        let mut stdout = io::stdout();
        let mut reader = stdin.lock();

        // Maximum line size to prevent OOM from a client sending a single huge line.
        const MAX_LINE_BYTES: usize = 10 * 1024 * 1024; // 10 MB

        tracing::info!("MCP server ready, waiting for requests...");

        let mut line = String::new();
        loop {
            line.clear();
            let bytes_read = (&mut reader)
                .take((MAX_LINE_BYTES + 1) as u64)
                .read_line(&mut line)
                .context("Failed to read line")?;
            if bytes_read == 0 {
                break; // EOF
            }

            if line.len() > MAX_LINE_BYTES
                || (line.len() >= MAX_LINE_BYTES && !line.ends_with('\n'))
            {
                tracing::error!(
                    "Rejecting oversized request: {} bytes (max {})",
                    line.len(),
                    MAX_LINE_BYTES
                );
                if !line.ends_with('\n') {
                    let mut drain_buf = [0u8; 8192];
                    let mut drained = 0usize;
                    const MAX_DRAIN_BYTES: usize = 100 * 1024 * 1024;
                    loop {
                        match reader.read(&mut drain_buf) {
                            Ok(0) => break,
                            Ok(n) => {
                                drained += n;
                                if drain_buf[..n].contains(&b'\n') || drained >= MAX_DRAIN_BYTES {
                                    break;
                                }
                            }
                            Err(_) => break,
                        }
                    }
                }
                let response = Response::error(None, INVALID_REQUEST, "Request too large");
                let response_json = serde_json::to_string(&response)?;
                writeln!(stdout, "{}", response_json)?;
                stdout.flush()?;
                continue;
            }

            if line.trim().is_empty() {
                continue;
            }

            tracing::debug!(
                "Received: ({} bytes) {}",
                line.len(),
                &line[..line.floor_char_boundary(line.len().min(200))]
            );

            if let Some(response) = handle_request(&ctx, &line) {
                let response_json = serde_json::to_string(&response)?;
                tracing::debug!("Sending: {}", response_json);

                writeln!(stdout, "{}", response_json)?;
                stdout.flush()?;
            }
        }
    }

    tracing::info!("Client disconnected, shutting down...");
    ctx.backend.finish();

    Ok(())
}

/// Handle a single JSON-RPC request (returns `None` for notifications).
fn handle_request<B: Backend>(ctx: &ServerContext<B>, line: &str) -> Option<Response> {
    let request: Request = match serde_json::from_str(line) {
        Ok(r) => r,
        Err(e) => {
            tracing::error!("Parse error: {}", e);
            return Some(Response::error(
                None,
                PARSE_ERROR,
                "Parse error: invalid JSON-RPC request",
            ));
        }
    };

    if request.jsonrpc != "2.0" {
        return Some(Response::error(
            request.id,
            INVALID_REQUEST,
            "Invalid JSON-RPC version, expected 2.0",
        ));
    }

    let is_notification = request.id.is_none();

    match request.method.as_str() {
        "initialize" => Some(handle_initialize(request.id)),
        "notifications/initialized" | "initialized" => {
            tracing::info!("Client initialized");
            None
        }
        "tools/list" => Some(handle_list_tools(request.id)),
        "tools/call" => Some(handle_call_tool(ctx, request.id, request.params)),
        "ping" => Some(handle_ping(request.id)),
        _ => {
            if is_notification {
                tracing::debug!("Ignoring unknown notification: {}", request.method);
                None
            } else {
                tracing::warn!("Unknown method: {}", request.method);
                Some(Response::error(
                    request.id,
                    METHOD_NOT_FOUND,
                    &format!("Unknown method: {}", request.method),
                ))
            }
        }
    }
}

fn handle_initialize(id: Option<Value>) -> Response {
    let instructions = format!(
        "sand is the user's long-term memory, shared by all agents and sessions: recall before work where earlier context could matter, and store preferences, decisions and durable facts (scope global unless specific to the current repository). All data stays on disk in a single SQLite file — no API keys required.\n\n\
         Environment variables (set before starting the server or CLI):\n\
         - SAND_DB: Override SQLite database path (default: ~/.sand/sand.db). \
         Useful for ephemeral or isolated storage, e.g. SAND_DB=/tmp/task-xyz.db sand store \"...\".\n\
         - SAND_EMBEDDING_MODEL: Override embedding model (default: all-MiniLM-L6-v2). \
         Options: {}.\n\n\
         sand is also available as a CLI: sand store, sand recall, sand list, sand forget, sand stats, sand export, sand import. \
         Run `sand --help` for details.",
        EmbeddingModel::ALL_NAMES
    );

    let result = InitializeResult {
        protocol_version: MCP_VERSION.to_string(),
        capabilities: ServerCapabilities {
            tools: ToolsCapability {
                list_changed: false,
            },
        },
        server_info: ServerInfo {
            name: "sand".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
        },
        instructions: Some(instructions),
    };

    Response::success(
        id,
        serde_json::to_value(result).expect("InitializeResult serialization"),
    )
}

fn handle_list_tools(id: Option<Value>) -> Response {
    let result = ListToolsResult { tools: get_tools() };
    Response::success(
        id,
        serde_json::to_value(result).expect("ListToolsResult serialization"),
    )
}

fn handle_call_tool<B: Backend>(
    ctx: &ServerContext<B>,
    id: Option<Value>,
    params: Option<Value>,
) -> Response {
    let params: CallToolParams = match params {
        Some(p) => match serde_json::from_value(p) {
            Ok(p) => p,
            Err(e) => {
                tracing::debug!("Invalid tool call params: {}", e);
                return Response::error(id, INVALID_PARAMS, "Invalid params");
            }
        },
        None => {
            return Response::error(id, INVALID_PARAMS, "Missing params");
        }
    };

    tracing::info!("Calling tool: {}", params.name);

    {
        const MAX_CALLS_PER_MINUTE: u64 = 600;
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;

        let mut state = ctx.rate_limit.lock().unwrap_or_else(|e| {
            tracing::warn!("Rate limiter mutex was poisoned, recovering with reset");
            let mut guard = e.into_inner();
            guard.window_start_ms = 0;
            guard.count = 0;
            guard
        });
        if now_ms.saturating_sub(state.window_start_ms) > 60_000 {
            state.window_start_ms = now_ms;
            state.count = 0;
        }
        state.count += 1;
        if state.count > MAX_CALLS_PER_MINUTE {
            let result =
                super::protocol::CallToolResult::error("Rate limit exceeded, try again later");
            return Response::success(
                id,
                serde_json::to_value(result).expect("CallToolResult serialization"),
            );
        }
    }

    let result = execute_tool(ctx, &params.name, params.arguments);

    Response::success(
        id,
        serde_json::to_value(result).expect("CallToolResult serialization"),
    )
}

fn handle_ping(id: Option<Value>) -> Response {
    Response::success(id, json!({}))
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_utf8_debug_slice_never_panics() {
        // Multi-byte UTF-8 boundary right at byte 200
        let line = format!("{}{}", "a".repeat(199), "日本語");
        let sliced = &line[..line.floor_char_boundary(line.len().min(200))];
        assert_eq!(sliced.len(), 199);
    }
}
