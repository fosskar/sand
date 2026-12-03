use std::path::Path;
use std::process::Command;

use serde_json::Value;

/// Run `sand --json` with `project` as the working directory; the store is next to it.
fn sand(project: &Path, args: &[&str]) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_sand"))
        .current_dir(project)
        .env("SAND_DB", project.parent().unwrap().join("sand.db"))
        .arg("--json")
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "sand {:?} failed: {}",
        args,
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn git_init_with_commit(dir: &Path, msg: &str) {
    for args in [
        &["init", "--quiet"][..],
        &["commit", "--quiet", "--allow-empty", "-m", msg][..],
    ] {
        let status = Command::new("git")
            .args(args)
            .current_dir(dir)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_AUTHOR_NAME", "Test")
            .env("GIT_AUTHOR_EMAIL", "test@test.com")
            .env("GIT_COMMITTER_NAME", "Test")
            .env("GIT_COMMITTER_EMAIL", "test@test.com")
            .status()
            .unwrap();
        assert!(status.success(), "git {args:?} failed");
    }
}

fn list(project: &Path, scope: &str) -> Vec<(String, String)> {
    sand(project, &["list", "--scope", scope])["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| {
            (
                i["id"].as_str().unwrap().to_string(),
                i["scope"].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

#[test]
#[ignore] // requires model download and git
fn test_cli_store_global_scope_is_global_and_non_git_defaults_to_global() {
    let tmp = tempfile::TempDir::new().unwrap();
    let (project_a, project_b, umbrella) = (
        tmp.path().join("a"),
        tmp.path().join("b"),
        tmp.path().join("umbrella"),
    );
    std::fs::create_dir(&project_a).unwrap();
    std::fs::create_dir(&project_b).unwrap();
    std::fs::create_dir(&umbrella).unwrap();
    git_init_with_commit(&project_a, "repo a");
    git_init_with_commit(&project_b, "repo b");

    let old_id = sand(
        &project_a,
        &[
            "store",
            "--scope",
            "global",
            "the user prefers tabs over spaces",
        ],
    )["id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(
        list(&project_a, "global"),
        vec![(old_id.clone(), "global".to_string())]
    );
    assert!(list(&project_a, "project").is_empty());

    let new_id = sand(
        &project_a,
        &[
            "store",
            "--scope",
            "global",
            "--replace",
            &old_id,
            "the user prefers tabs over spaces, width 4",
        ],
    )["id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(
        list(&project_a, "global"),
        vec![(new_id.clone(), "global".to_string())]
    );
    assert!(list(&project_a, "project").is_empty());
    assert_eq!(list(&project_a, "all").len(), 1);

    let recall = sand(
        &project_b,
        &["recall", "the user prefers tabs over spaces, width 4"],
    );
    let hit = recall["results"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["id"] == new_id.as_str())
        .expect("recall should return the global item");
    assert!(hit.get("cross_project").is_none(), "got: {}", hit);

    // Non-git directory ("umbrella") automatically stores and lists in global scope by default.
    let umbrella_stored = sand(&umbrella, &["store", "workspace umbrella note"]);
    assert_eq!(umbrella_stored["scope"], "global");
    let default_umbrella_list = sand(&umbrella, &["list"])["items"]
        .as_array()
        .unwrap()
        .len();
    assert_eq!(default_umbrella_list, 2);

    sand(&project_b, &["forget", &new_id]);
    sand(
        &project_a,
        &["forget", umbrella_stored["id"].as_str().unwrap()],
    );
    assert!(list(&project_a, "all").is_empty());
}
