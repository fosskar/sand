use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use sand::backend::{Backend, BackendError, LocalBackend, RemoteBackend, StoreRequest};
use sand::graph::GraphStore;
use sand::item::Item;
use sand::server::{AuthConfig, ServerHandle, resolve_server_token};
use sand::{Database, Embedder, ListScope, StoreScope};
use serde_json::{Value, json};

const PROJ_A: &str = "00000000000000000000000000000000000000aa";
const PROJ_B: &str = "00000000000000000000000000000000000000bb";

/// Seed a SQLite database directly without loading the neural embedder so HTTP tests run offline.
fn seed_offline_db(db_path: &Path) -> (String, String, String) {
    let mut db = Database::open(db_path, None).unwrap();

    let mut item_a = Item::new("project A note").with_project_id(PROJ_A);
    item_a.embedding = vec![1.0, 0.0, 0.0, 0.0];
    let id_a = item_a.id.clone();
    db.insert_item_and_chunks(&item_a, &[]).unwrap();

    let mut item_b = Item::new("project B note").with_project_id(PROJ_B);
    item_b.embedding = vec![0.0, 1.0, 0.0, 0.0];
    let id_b = item_b.id.clone();
    db.insert_item_and_chunks(&item_b, &[]).unwrap();

    let mut item_g = Item::new("global preference: concise answers");
    item_g.embedding = vec![0.0, 0.0, 1.0, 0.0];
    let id_g = item_g.id.clone();
    db.insert_item_and_chunks(&item_g, &[]).unwrap();

    let graph = GraphStore::open(db_path).unwrap();
    graph.add_node(&id_a, Some(PROJ_A), 1_700_000_000).unwrap();
    graph.add_node(&id_b, Some(PROJ_B), 1_700_000_000).unwrap();
    graph.add_node(&id_g, None, 1_700_000_000).unwrap();
    graph
        .add_related_edge(&id_a, &id_g, 0.9, "related")
        .unwrap();

    (id_a, id_b, id_g)
}

#[test]
fn test_server_loopback_open_and_remote_backend_scoping() {
    let tmp = tempfile::TempDir::new().unwrap();
    let db_path = tmp.path().join("sand.db");
    let (id_a, id_b, id_g) = seed_offline_db(&db_path);

    let srv = ServerHandle::start(
        "127.0.0.1:0",
        LocalBackend::new(db_path, None),
        &AuthConfig::default(),
    )
    .unwrap();
    assert!(!srv.has_auth());
    let base_url = format!("http://{}", srv.addr());

    // /health works unauthenticated
    let health_bytes = ureq::get(&format!("{base_url}/health"))
        .call()
        .unwrap()
        .into_body()
        .read_to_vec()
        .unwrap();
    let health: Value = serde_json::from_slice(&health_bytes).unwrap();
    assert_eq!(health["status"], "ok");

    let client_a = RemoteBackend::new(&base_url, Some(PROJ_A.into()), None);
    let client_b = RemoteBackend::new(&base_url, Some(PROJ_B.into()), None);

    let stats = client_a.stats().unwrap();
    assert!(stats.exists);
    assert_eq!(stats.item_count, 3);
    assert!(stats.size_bytes > 0);

    let list_a = client_a.list(10, ListScope::Project).unwrap();
    assert_eq!(list_a.len(), 1);
    assert_eq!(list_a[0].id, id_a);

    let list_b = client_b.list(10, ListScope::Project).unwrap();
    assert_eq!(list_b.len(), 1);
    assert_eq!(list_b[0].id, id_b);

    let list_g = client_a.list(10, ListScope::Global).unwrap();
    assert_eq!(list_g.len(), 1);
    assert_eq!(list_g[0].id, id_g);

    let mut exported = Vec::new();
    let exp_stats = client_a.export(&mut exported).unwrap();
    assert_eq!(exp_stats.items, 3);
    assert_eq!(exp_stats.edges, 1);

    // Cross-project forget returns OtherProject (HTTP 403)
    let cross_err = client_b.forget(&id_a).unwrap_err();
    assert!(matches!(cross_err, BackendError::OtherProject(_)));

    // Missing ID returns NotFound (HTTP 404)
    let missing_err = client_a
        .forget("00000000-0000-0000-0000-000000000000")
        .unwrap_err();
    assert!(matches!(missing_err, BackendError::NotFound(_)));

    // Same-project forget succeeds
    client_a.forget(&id_a).unwrap();
    assert_eq!(client_a.stats().unwrap().item_count, 2);
}

#[test]
fn test_server_bearer_auth_and_non_loopback_token_generation() {
    let tmp = tempfile::TempDir::new().unwrap();
    let db_path = tmp.path().join("sand.db");
    seed_offline_db(&db_path);

    // Non-loopback auto-generates <db_dir>/token with 0600 permissions once, then reuses it
    let non_loopback: std::net::SocketAddr = "0.0.0.0:7263".parse().unwrap();
    let generated = resolve_server_token(non_loopback, &db_path, &AuthConfig::default())
        .unwrap()
        .expect("token should be auto-generated");
    assert_eq!(generated.len(), 64);

    let token_file = tmp.path().join("token");
    assert!(token_file.exists());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&token_file).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }
    let reused = resolve_server_token(non_loopback, &db_path, &AuthConfig::default())
        .unwrap()
        .unwrap();
    assert_eq!(generated, reused);

    assert!(
        resolve_server_token(
            non_loopback,
            &db_path,
            &AuthConfig {
                no_auth: true,
                ..Default::default()
            }
        )
        .unwrap()
        .is_none()
    );

    // Start server on loopback WITH explicit token_file
    let srv = ServerHandle::start(
        "127.0.0.1:0",
        LocalBackend::new(db_path, None),
        &AuthConfig {
            token_file: Some(token_file),
            token: None,
            no_auth: false,
        },
    )
    .unwrap();
    assert!(srv.has_auth());
    let base_url = format!("http://{}", srv.addr());

    // /health stays unauthenticated
    let health_resp = ureq::get(&format!("{base_url}/health")).call().unwrap();
    assert_eq!(health_resp.status().as_u16(), 200);

    // Missing or wrong token fails authentication
    let unauth = RemoteBackend::new(&base_url, None, None);
    let err = unauth.stats().unwrap_err();
    assert!(err.to_string().contains("Authentication failed"), "{err}");

    let wrong = RemoteBackend::new(&base_url, None, Some("wrong-token".into()));
    assert!(
        wrong
            .stats()
            .unwrap_err()
            .to_string()
            .contains("Authentication failed")
    );

    // Correct token succeeds
    let authed = RemoteBackend::new(&base_url, None, Some(generated));
    assert_eq!(authed.stats().unwrap().item_count, 3);
}

#[test]
fn test_server_http_mcp_endpoint() {
    let tmp = tempfile::TempDir::new().unwrap();
    let db_path = tmp.path().join("sand.db");
    let (id_a, id_b, id_g) = seed_offline_db(&db_path);

    let srv = ServerHandle::start(
        "127.0.0.1:0",
        LocalBackend::new(db_path, None),
        &AuthConfig {
            token: Some("mcp-secret".into()),
            ..Default::default()
        },
    )
    .unwrap();
    let base_url = format!("http://{}", srv.addr());
    let agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .build()
        .new_agent();

    // Unauthenticated POST /mcp -> 401
    let unauth = agent
        .post(&format!("{base_url}/mcp"))
        .header("Content-Type", "application/json")
        .send(b"{}")
        .unwrap();
    assert_eq!(unauth.status().as_u16(), 401);

    // GET /mcp -> 405 Method Not Allowed (stateless Streamable HTTP)
    let get_mcp = agent
        .get(&format!("{base_url}/mcp"))
        .header("Authorization", "Bearer mcp-secret")
        .call()
        .unwrap();
    assert_eq!(get_mcp.status().as_u16(), 405);

    // notifications/initialized -> 202 Accepted
    let notif = agent
        .post(&format!("{base_url}/mcp"))
        .header("Authorization", "Bearer mcp-secret")
        .header("Content-Type", "application/json")
        .send(
            json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            })
            .to_string()
            .as_bytes(),
        )
        .unwrap();
    assert_eq!(notif.status().as_u16(), 202);

    // tools/call list (global default when no ?project) -> returns global item
    let call_list = agent
        .post(&format!("{base_url}/mcp"))
        .header("Authorization", "Bearer mcp-secret")
        .header("Content-Type", "application/json")
        .send(
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": { "name": "list", "arguments": {} }
            })
            .to_string()
            .as_bytes(),
        )
        .unwrap();
    assert_eq!(call_list.status().as_u16(), 200);
    let rpc: Value = serde_json::from_slice(&call_list.into_body().read_to_vec().unwrap()).unwrap();
    let text = rpc["result"]["content"][0]["text"].as_str().unwrap();
    assert!(text.contains(&id_g), "got: {text}");
    assert!(!text.contains(&id_a), "got: {text}");

    // tools/call with ?project=PROJ_A scopes list and enforces cross-project forget isolation
    let proj_list = agent
        .post(&format!("{base_url}/mcp?project={PROJ_A}"))
        .header("Authorization", "Bearer mcp-secret")
        .header("Content-Type", "application/json")
        .send(
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": { "name": "list", "arguments": {} }
            })
            .to_string()
            .as_bytes(),
        )
        .unwrap();
    let rpc_a: Value =
        serde_json::from_slice(&proj_list.into_body().read_to_vec().unwrap()).unwrap();
    let text_a = rpc_a["result"]["content"][0]["text"].as_str().unwrap();
    assert!(text_a.contains(&id_a), "got: {text_a}");
    assert!(!text_a.contains(&id_b), "got: {text_a}");

    let cross_forget = agent
        .post(&format!("{base_url}/mcp?project={PROJ_A}"))
        .header("Authorization", "Bearer mcp-secret")
        .header("Content-Type", "application/json")
        .send(
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": { "name": "forget", "arguments": { "id": id_b } }
            })
            .to_string()
            .as_bytes(),
        )
        .unwrap();
    let rpc_err: Value =
        serde_json::from_slice(&cross_forget.into_body().read_to_vec().unwrap()).unwrap();
    assert_eq!(rpc_err["result"]["isError"], true);
}

#[test]
fn test_cli_remote_env_and_offline_hook_fallback() {
    let tmp = tempfile::TempDir::new().unwrap();
    let db_path = tmp.path().join("server.db");
    let (_, _, id_g) = seed_offline_db(&db_path);

    let token_path = tmp.path().join("client.token");
    std::fs::write(&token_path, "cli-token\n").unwrap();

    let srv = ServerHandle::start(
        "127.0.0.1:0",
        LocalBackend::new(db_path, None),
        &AuthConfig {
            token: Some("cli-token".into()),
            ..Default::default()
        },
    )
    .unwrap();
    let base_url = format!("http://{}", srv.addr());

    // CLI `sand --json list` over SAND_URL + SAND_TOKEN_FILE (in non-git tmp dir -> global scope)
    let out = Command::new(env!("CARGO_BIN_EXE_sand"))
        .current_dir(tmp.path())
        .env("SAND_URL", &base_url)
        .env("SAND_TOKEN_FILE", &token_path)
        .env_remove("SAND_DB")
        .args(["--json", "list"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let list_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(list_json["count"], 1);
    assert_eq!(list_json["items"][0]["id"], id_g);

    // Explicit SAND_DB overrides ambient SAND_URL so local isolation always works
    let isolated_out = Command::new(env!("CARGO_BIN_EXE_sand"))
        .current_dir(tmp.path())
        .env("SAND_URL", &base_url)
        .env("SAND_DB", tmp.path().join("isolated.db"))
        .args(["--json", "stats"])
        .output()
        .unwrap();
    assert!(isolated_out.status.success());
    let stats_json: Value = serde_json::from_slice(&isolated_out.stdout).unwrap();
    assert_eq!(stats_json["exists"], false);

    // Offline / unreachable SAND_URL in `sand hook recall` exits 0 cleanly and increments tries
    srv.shutdown();
    let mut hook_child = Command::new(env!("CARGO_BIN_EXE_sand"))
        .current_dir(tmp.path())
        .env("SAND_URL", &base_url)
        .env("XDG_RUNTIME_DIR", tmp.path())
        .env_remove("SAND_DB")
        .args(["hook", "recall", "--max-tries", "3"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let hook_in = json!({
        "prompt": "what style should I use",
        "cwd": tmp.path(),
        "session_id": "offline-1"
    });
    serde_json::to_writer(hook_child.stdin.take().unwrap(), &hook_in).unwrap();
    let hook_out = hook_child.wait_with_output().unwrap();
    assert!(hook_out.status.success());
    assert!(hook_out.stdout.is_empty());
    assert_eq!(
        std::fs::read_to_string(tmp.path().join("sand-recall/offline-1"))
            .unwrap()
            .trim(),
        "1"
    );
}

#[test]
#[ignore] // requires model download
fn test_remote_store_recall_import_and_mcp_roundtrip() {
    let tmp = tempfile::TempDir::new().unwrap();
    let embedder = Arc::new(Embedder::new().unwrap());

    let srv1 = ServerHandle::start(
        "127.0.0.1:0",
        LocalBackend::new(tmp.path().join("s1.db"), None).with_background_work(embedder.clone()),
        &AuthConfig::default(),
    )
    .unwrap();
    let url1 = format!("http://{}", srv1.addr());

    let client_a = RemoteBackend::new(&url1, Some(PROJ_A.into()), None);
    let client_b = RemoteBackend::new(&url1, Some(PROJ_B.into()), None);

    let stored_a = client_a
        .store(StoreRequest {
            content: "Caddy proxies sand.nx3.eu to 127.0.0.1:7263".into(),
            scope: StoreScope::Project,
            replace_id: None,
            created_at: None,
        })
        .unwrap();
    assert_eq!(stored_a.scope, StoreScope::Project);

    let recalled_b = client_b.recall("what port is sand proxied to", 5).unwrap();
    assert_eq!(recalled_b.result.results[0].id, stored_a.id);
    assert_eq!(
        recalled_b.result.results[0].project_id.as_deref(),
        Some(PROJ_A)
    );

    // Export from server 1 and import into server 2 over HTTP
    let mut jsonl = Vec::new();
    assert_eq!(client_a.export(&mut jsonl).unwrap().items, 1);

    let srv2 = ServerHandle::start(
        "127.0.0.1:0",
        LocalBackend::new(tmp.path().join("s2.db"), None).with_background_work(embedder),
        &AuthConfig::default(),
    )
    .unwrap();
    let client2 = RemoteBackend::new(format!("http://{}", srv2.addr()), Some(PROJ_A.into()), None);
    let imp = client2.import(&mut std::io::Cursor::new(&jsonl)).unwrap();
    assert_eq!(imp.items_imported, 1);
    assert_eq!(
        client2.list(10, ListScope::Project).unwrap()[0].id,
        stored_a.id
    );
}
