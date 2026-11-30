//! sand MCP server and CLI.

fn main() -> anyhow::Result<()> {
    // Cap Rayon's default global pool on many-core hosts unless the user set RAYON_NUM_THREADS:
    // single-sentence BERT matmuls ([1, seq_len, 384]) are ~3x faster with 4 threads than 32
    // due to thread-pool wakeup overhead.
    // SAFETY: called at the start of `main` before any other threads exist in the process.
    if std::env::var_os("RAYON_NUM_THREADS").is_none()
        && std::thread::available_parallelism().is_ok_and(|n| n.get() > 4)
    {
        unsafe {
            std::env::set_var("RAYON_NUM_THREADS", "4");
        }
    }
    sand::cli::run()
}
