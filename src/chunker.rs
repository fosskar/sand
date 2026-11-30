//! Chunking logic for splitting documents into searchable pieces.
//!
//! Uses a three-pass approach for all content types:
//! 1. First pass: Split by semantic boundaries (headers, functions, paragraphs)
//! 2. Second pass: If any chunk exceeds max size, recursively split further
//! 3. Third pass: Merge small chunks (respecting boundaries and max size)

/// Content type of a note (used for smart chunking).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ContentType {
    /// Plain text content
    #[default]
    Text,
    /// Markdown formatted content
    Markdown,
    /// JSON data
    Json,
    /// YAML data
    Yaml,
    /// Source code
    Code,
}

/// Configuration for chunking.
#[derive(Debug, Clone)]
pub struct ChunkingConfig {
    /// Minimum content length before chunking is applied (default: 1000 chars)
    pub min_chunk_threshold: usize,
    /// Maximum chunk size in bytes/chars (default: 800)
    pub max_chunk_size: usize,
    /// Minimum chunk size - merge if below (default: 200)
    pub min_chunk_size: usize,
    /// Overlap between chunks (default: 100)
    pub chunk_overlap: usize,
}

impl Default for ChunkingConfig {
    fn default() -> Self {
        Self {
            min_chunk_threshold: 1000,
            max_chunk_size: 800,
            min_chunk_size: 200,
            chunk_overlap: 100,
        }
    }
}

/// Result of chunking a piece of content.
#[derive(Debug, Clone)]
pub struct ChunkResult {
    /// The chunk content
    pub content: String,
    /// Optional context (e.g., parent header for markdown, function signature for code)
    pub context: Option<String>,
    /// Whether this chunk represents a major boundary (header, function) — don't merge across
    pub is_boundary: bool,
}

impl ChunkResult {
    fn new(content: String) -> Self {
        Self {
            content,
            context: None,
            is_boundary: false,
        }
    }

    fn with_context(mut self, context: Option<String>) -> Self {
        self.context = context;
        self
    }

    fn with_boundary(mut self, is_boundary: bool) -> Self {
        self.is_boundary = is_boundary;
        self
    }
}

/// Chunk content based on content type.
pub fn chunk_content(
    content: &str,
    content_type: ContentType,
    config: &ChunkingConfig,
) -> Vec<ChunkResult> {
    if content.chars().count() < config.min_chunk_threshold {
        return vec![ChunkResult::new(content.to_string())];
    }

    let chunks = match content_type {
        ContentType::Markdown => chunk_markdown(content),
        ContentType::Json => chunk_json(content, config),
        ContentType::Yaml => chunk_yaml(content),
        ContentType::Code => chunk_code(content),
        ContentType::Text => chunk_text(content, config),
    };

    let chunks = enforce_max_size(chunks, config);
    merge_small_chunks(chunks, config.min_chunk_size, config.max_chunk_size)
}

// ============================================================================
// Helper Functions
// ============================================================================

/// Split text at sentence boundaries.
fn split_at_sentences(text: &str) -> Vec<&str> {
    let mut sentences = Vec::new();
    let mut start = 0;
    let mut char_indices = text.char_indices().peekable();

    while let Some((i, ch)) = char_indices.next() {
        if matches!(ch, '.' | '?' | '!' | '。' | '？' | '！') {
            let end = i + ch.len_utf8();
            let at_end_or_ws = match char_indices.peek() {
                None => true,
                Some(&(_, next_ch)) => next_ch == ' ' || next_ch == '\n' || next_ch == '\t',
            };
            if at_end_or_ws {
                if start < end {
                    sentences.push(&text[start..end]);
                }
                while let Some(&(_, next_ch)) = char_indices.peek() {
                    if next_ch == ' ' || next_ch == '\n' || next_ch == '\t' {
                        char_indices.next();
                    } else {
                        break;
                    }
                }
                start = match char_indices.peek() {
                    Some(&(idx, _)) => idx,
                    None => text.len(),
                };
            }
        }
    }

    if start < text.len() {
        sentences.push(&text[start..]);
    }

    if sentences.is_empty() && !text.is_empty() {
        sentences.push(text);
    }

    sentences
}

/// Recursively split content: paragraphs -> sentences -> chars.
fn recursive_split(
    text: &str,
    max_size: usize,
    context: Option<String>,
    overlap: usize,
) -> Vec<ChunkResult> {
    if text.len() <= max_size {
        return vec![ChunkResult::new(text.to_string()).with_context(context)];
    }

    let paragraphs: Vec<&str> = text.split("\n\n").collect();
    if paragraphs.len() > 1 {
        let mut chunks = Vec::new();
        let mut current_chunk = String::new();

        for (i, para) in paragraphs.iter().enumerate() {
            let sep = if i > 0 { "\n\n" } else { "" };
            let para_with_sep = format!("{}{}", sep, para);

            if !current_chunk.is_empty() && current_chunk.len() + para_with_sep.len() > max_size {
                chunks.push(ChunkResult::new(current_chunk.clone()).with_context(context.clone()));
                current_chunk = get_overlap_text(&current_chunk, overlap);
            }

            current_chunk.push_str(&para_with_sep);
        }

        if !current_chunk.is_empty() {
            if current_chunk.len() > max_size {
                chunks.extend(split_by_sentences(
                    &current_chunk,
                    max_size,
                    context,
                    overlap,
                ));
            } else {
                chunks.push(ChunkResult::new(current_chunk).with_context(context));
            }
        }

        return chunks;
    }

    split_by_sentences(text, max_size, context, overlap)
}

/// Split text by sentences, falling back to character split.
fn split_by_sentences(
    text: &str,
    max_size: usize,
    context: Option<String>,
    overlap: usize,
) -> Vec<ChunkResult> {
    let sentences = split_at_sentences(text);

    if sentences.len() <= 1 {
        return split_by_chars(text, max_size, context, overlap);
    }

    let mut chunks = Vec::new();
    let mut current_chunk = String::new();

    for sentence in sentences {
        let sep = if !current_chunk.is_empty() { " " } else { "" };
        let sentence_with_sep = format!("{}{}", sep, sentence);

        if !current_chunk.is_empty() && current_chunk.len() + sentence_with_sep.len() > max_size {
            chunks.push(ChunkResult::new(current_chunk.clone()).with_context(context.clone()));
            current_chunk = get_overlap_text(&current_chunk, overlap);
        }

        current_chunk.push_str(&sentence_with_sep);
    }

    if !current_chunk.is_empty() {
        if current_chunk.len() > max_size {
            chunks.extend(split_by_chars(&current_chunk, max_size, context, overlap));
        } else {
            chunks.push(ChunkResult::new(current_chunk).with_context(context));
        }
    }

    chunks
}

/// Split text by characters (last resort), always snapping to UTF-8 char boundaries.
fn split_by_chars(
    text: &str,
    max_size: usize,
    context: Option<String>,
    overlap: usize,
) -> Vec<ChunkResult> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0;
    let effective_overlap = overlap.min(max_size / 2);

    while start < text.len() {
        let end = (start + max_size).min(text.len());

        let actual_end = if end < text.len() {
            find_word_boundary_bytes(bytes, start, end)
        } else {
            end
        };

        let actual_end = if actual_end <= start {
            (start + max_size).min(text.len())
        } else {
            actual_end
        };

        let actual_end = text.ceil_char_boundary(actual_end);

        chunks.push(
            ChunkResult::new(text[start..actual_end].to_string()).with_context(context.clone()),
        );

        let next_start = text.ceil_char_boundary(actual_end.saturating_sub(effective_overlap));
        start = if next_start <= start {
            actual_end
        } else {
            next_start
        };
    }

    if chunks.is_empty() && !text.is_empty() {
        chunks.push(ChunkResult::new(text.to_string()).with_context(context));
    }

    chunks
}

fn find_word_boundary_bytes(bytes: &[u8], start: usize, target: usize) -> usize {
    let search_start = target.saturating_sub(50).max(start);
    for i in (search_start..target).rev() {
        if bytes[i] == b' ' || bytes[i] == b'\n' {
            return i + 1;
        }
    }
    target
}

fn get_overlap_text(text: &str, overlap: usize) -> String {
    if text.len() <= overlap {
        return text.to_string();
    }
    let actual_start = find_overlap_start_bytes(text, overlap);
    text[actual_start..].to_string()
}

fn find_overlap_start_bytes(text: &str, target_overlap: usize) -> usize {
    let bytes = text.as_bytes();
    if bytes.len() <= target_overlap {
        return 0;
    }

    let start_search = bytes.len().saturating_sub(target_overlap + 50);
    let end_search = bytes
        .len()
        .saturating_sub(target_overlap.saturating_sub(50));

    for i in (start_search..end_search).rev() {
        if bytes[i] == b'\n' || bytes[i] == b'.' || bytes[i] == b' ' {
            return i + 1;
        }
    }

    text.ceil_char_boundary(bytes.len().saturating_sub(target_overlap))
}

fn enforce_max_size(chunks: Vec<ChunkResult>, config: &ChunkingConfig) -> Vec<ChunkResult> {
    let mut result = Vec::new();
    for chunk in chunks {
        if chunk.content.len() > config.max_chunk_size {
            result.extend(recursive_split(
                &chunk.content,
                config.max_chunk_size,
                chunk.context,
                config.chunk_overlap,
            ));
        } else {
            result.push(chunk);
        }
    }
    result
}

fn merge_small_chunks(
    chunks: Vec<ChunkResult>,
    min_size: usize,
    max_size: usize,
) -> Vec<ChunkResult> {
    if chunks.is_empty() {
        return chunks;
    }

    let mut result: Vec<ChunkResult> = Vec::new();

    for chunk in chunks {
        if chunk.content.len() >= min_size || chunk.is_boundary {
            result.push(chunk);
        } else if let Some(last) = result.last_mut() {
            let merged_len = last.content.len() + 2 + chunk.content.len();
            if !last.is_boundary && merged_len <= max_size {
                last.content.push_str("\n\n");
                last.content.push_str(&chunk.content);
                if chunk.context.is_some() {
                    last.context = chunk.context;
                }
            } else {
                result.push(chunk);
            }
        } else {
            result.push(chunk);
        }
    }

    result
}

// ============================================================================
// Markdown Chunking
// ============================================================================

struct MarkdownSection {
    header_path: Vec<String>,
    content: String,
}

fn parse_markdown_sections(content: &str) -> Vec<MarkdownSection> {
    let mut sections = Vec::new();
    let mut current_section = String::new();
    let mut header_stack: Vec<(usize, String)> = Vec::new();
    let mut first = true;

    for line in content.lines() {
        let line_with_newline = if !first {
            format!("\n{}", line)
        } else {
            first = false;
            line.to_string()
        };

        if let Some(level) = get_header_level(line) {
            if !current_section.is_empty() {
                sections.push(MarkdownSection {
                    header_path: header_stack.iter().map(|(_, h)| h.clone()).collect(),
                    content: std::mem::take(&mut current_section),
                });
            }

            while header_stack.last().is_some_and(|(l, _)| *l >= level) {
                header_stack.pop();
            }
            header_stack.push((level, line.to_string()));
            current_section = line_with_newline.trim_start_matches('\n').to_string();
        } else {
            current_section.push_str(&line_with_newline);
        }
    }

    if !current_section.is_empty() {
        sections.push(MarkdownSection {
            header_path: header_stack.iter().map(|(_, h)| h.clone()).collect(),
            content: current_section,
        });
    }

    if sections.is_empty() {
        sections.push(MarkdownSection {
            header_path: vec![],
            content: content.to_string(),
        });
    }

    sections
}

fn get_header_level(line: &str) -> Option<usize> {
    let trimmed = line.trim_start();
    if !trimmed.starts_with('#') {
        return None;
    }

    let level = trimmed.chars().take_while(|&c| c == '#').count();
    if (1..=6).contains(&level) && trimmed.chars().nth(level) == Some(' ') {
        return Some(level);
    }
    None
}

fn format_header_path(path: &[String]) -> Option<String> {
    if path.is_empty() {
        None
    } else {
        Some(path.join(" > "))
    }
}

fn chunk_markdown(content: &str) -> Vec<ChunkResult> {
    parse_markdown_sections(content)
        .into_iter()
        .map(|section| {
            let is_boundary = !section.header_path.is_empty();
            let context = format_header_path(&section.header_path);
            ChunkResult::new(section.content)
                .with_context(context)
                .with_boundary(is_boundary)
        })
        .collect()
}

// ============================================================================
// Text Chunking
// ============================================================================

fn chunk_text(content: &str, config: &ChunkingConfig) -> Vec<ChunkResult> {
    let mut chunks = Vec::new();
    let mut current_chunk = String::new();

    for (i, para) in content.split("\n\n").enumerate() {
        let sep = if i > 0 { "\n\n" } else { "" };
        let para_with_sep = format!("{}{}", sep, para);

        if !current_chunk.is_empty()
            && current_chunk.len() + para_with_sep.len() > config.max_chunk_size
        {
            chunks.push(ChunkResult::new(current_chunk.clone()));
            current_chunk = get_overlap_text(&current_chunk, config.chunk_overlap);
        }

        current_chunk.push_str(&para_with_sep);
    }

    if !current_chunk.is_empty() {
        chunks.push(ChunkResult::new(current_chunk));
    }

    if chunks.is_empty() {
        chunks.push(ChunkResult::new(content.to_string()));
    }

    chunks
}

// ============================================================================
// Code Chunking
// ============================================================================

const CODE_BOUNDARY_PATTERNS: &[&str] = &[
    // Rust
    "fn ",
    "pub fn ",
    "async fn ",
    "pub async fn ",
    "impl ",
    "struct ",
    "enum ",
    "trait ",
    "mod ",
    "const ",
    "static ",
    "type ",
    "#[",
    "//!",
    // Go
    "func ",
    // Python
    "def ",
    "class ",
    "async def ",
    // JavaScript/TypeScript
    "function ",
    "async function ",
    "export ",
    "export default",
    "module.exports",
    "let ",
    "var ",
    "interface ",
    // C/C++
    "void ",
    "int ",
    "char ",
    "double ",
    "float ",
    "#define ",
    "#include ",
];

fn extract_code_context(line: &str) -> String {
    let trimmed = line.trim();

    if let Some(paren_pos) = trimmed.find('(') {
        let signature = &trimmed[..paren_pos];
        if signature.contains(' ') {
            let cut = trimmed.floor_char_boundary(paren_pos.min(60));
            return format!("{}...", &trimmed[..cut]);
        }
    }

    for keyword in &[
        "struct ",
        "class ",
        "impl ",
        "trait ",
        "interface ",
        "enum ",
    ] {
        if let Some(rest) = trimmed.strip_prefix(keyword) {
            let name_end = rest
                .find(|c: char| !c.is_alphanumeric() && c != '_' && c != '<' && c != '>')
                .unwrap_or(rest.len());
            let cut = rest.floor_char_boundary(name_end.min(50));
            return format!("{}{}", keyword, &rest[..cut]);
        }
    }

    trimmed.chars().take(60).collect()
}

fn is_code_boundary(line: &str) -> bool {
    let trimmed = line.trim_start();
    CODE_BOUNDARY_PATTERNS
        .iter()
        .any(|p| trimmed.starts_with(p))
}

fn chunk_code(content: &str) -> Vec<ChunkResult> {
    let mut chunks = Vec::new();
    let mut current_chunk = String::new();
    let mut current_context: Option<String> = None;
    let mut is_at_boundary = false;
    let mut first = true;

    for line in content.lines() {
        let line_with_newline = if !first {
            format!("\n{}", line)
        } else {
            first = false;
            line.to_string()
        };

        let boundary = is_code_boundary(line);

        if boundary && !current_chunk.is_empty() && current_chunk.len() > 100 {
            chunks.push(
                ChunkResult::new(std::mem::take(&mut current_chunk))
                    .with_context(current_context.clone())
                    .with_boundary(is_at_boundary),
            );
            is_at_boundary = true;
        }

        if boundary {
            current_context = Some(extract_code_context(line));
            is_at_boundary = true;
        }

        current_chunk.push_str(&line_with_newline);
    }

    if !current_chunk.is_empty() {
        chunks.push(
            ChunkResult::new(current_chunk)
                .with_context(current_context)
                .with_boundary(is_at_boundary),
        );
    }

    if chunks.is_empty() {
        chunks.push(ChunkResult::new(content.to_string()));
    }

    chunks
}

// ============================================================================
// JSON Chunking
// ============================================================================

fn chunk_json(content: &str, config: &ChunkingConfig) -> Vec<ChunkResult> {
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(content) {
        let chunks = chunk_json_value(&value, config, vec![]);
        if !chunks.is_empty() {
            return chunks;
        }
    }
    chunk_text(content, config)
}

fn chunk_json_value(
    value: &serde_json::Value,
    config: &ChunkingConfig,
    path: Vec<String>,
) -> Vec<ChunkResult> {
    let mut chunks = Vec::new();

    match value {
        serde_json::Value::Object(map) => {
            let mut current_chunk = String::from("{\n");
            let entries: Vec<_> = map.iter().collect();

            for (i, (key, val)) in entries.iter().enumerate() {
                let val_str = serde_json::to_string_pretty(val).unwrap_or_default();
                let entry = if i < entries.len() - 1 {
                    format!("  \"{}\": {},\n", key, val_str)
                } else {
                    format!("  \"{}\": {}\n", key, val_str)
                };

                let mut new_path = path.clone();
                new_path.push((*key).clone());
                let path_str = new_path.join(".");

                if entry.len() > config.max_chunk_size {
                    if current_chunk.len() > 3 {
                        current_chunk.push('}');
                        let context = (!path.is_empty()).then(|| path.join("."));
                        chunks.push(
                            ChunkResult::new(current_chunk)
                                .with_context(context)
                                .with_boundary(true),
                        );
                        current_chunk = String::from("{\n");
                    }

                    chunks.extend(chunk_json_value(val, config, new_path));
                    continue;
                }

                if current_chunk.len() + entry.len() > config.max_chunk_size
                    && current_chunk.len() > 3
                {
                    current_chunk.push('}');
                    chunks.push(
                        ChunkResult::new(current_chunk)
                            .with_context(Some(path_str))
                            .with_boundary(true),
                    );
                    current_chunk = String::from("{\n");
                }

                current_chunk.push_str(&entry);
            }

            current_chunk.push('}');
            if current_chunk.len() > 3 {
                let context = (!path.is_empty()).then(|| path.join("."));
                chunks.push(
                    ChunkResult::new(current_chunk)
                        .with_context(context)
                        .with_boundary(true),
                );
            }
        }
        serde_json::Value::Array(arr) => {
            let mut current_chunk = String::from("[\n");

            for (i, val) in arr.iter().enumerate() {
                let val_str = serde_json::to_string_pretty(val).unwrap_or_default();
                let entry = if i < arr.len() - 1 {
                    format!("  {},\n", val_str)
                } else {
                    format!("  {}\n", val_str)
                };

                let mut new_path = path.clone();
                new_path.push(format!("[{}]", i));
                let path_str = new_path.join(".");

                if current_chunk.len() + entry.len() > config.max_chunk_size
                    && current_chunk.len() > 3
                {
                    current_chunk.push(']');
                    chunks.push(
                        ChunkResult::new(current_chunk)
                            .with_context(Some(path_str))
                            .with_boundary(true),
                    );
                    current_chunk = String::from("[\n");
                }

                current_chunk.push_str(&entry);
            }

            current_chunk.push(']');
            if current_chunk.len() > 3 {
                let context = (!path.is_empty()).then(|| path.join("."));
                chunks.push(
                    ChunkResult::new(current_chunk)
                        .with_context(context)
                        .with_boundary(true),
                );
            }
        }
        _ => {
            let content = serde_json::to_string_pretty(value).unwrap_or_default();
            let context = (!path.is_empty()).then(|| path.join("."));
            chunks.push(
                ChunkResult::new(content)
                    .with_context(context)
                    .with_boundary(false),
            );
        }
    }

    chunks
}

// ============================================================================
// YAML Chunking
// ============================================================================

fn chunk_yaml(content: &str) -> Vec<ChunkResult> {
    let mut chunks = Vec::new();
    let mut current_chunk = String::new();
    let mut key_stack: Vec<(usize, String)> = Vec::new();
    let mut first = true;

    for line in content.lines() {
        let line_with_newline = if !first {
            format!("\n{}", line)
        } else {
            first = false;
            line.to_string()
        };

        let indent = line.len() - line.trim_start().len();
        let trimmed = line.trim();

        let is_key_line = !trimmed.starts_with('-')
            && !trimmed.starts_with('#')
            && !trimmed.starts_with('"')
            && !trimmed.starts_with('\'')
            && !trimmed.starts_with('{')
            && !trimmed.starts_with('[')
            && trimmed.contains(':')
            && !trimmed.contains("://");

        if is_key_line && let Some(key) = trimmed.split(':').next() {
            let key = key.trim().to_string();
            while key_stack.last().is_some_and(|(i, _)| *i >= indent) {
                key_stack.pop();
            }
            key_stack.push((indent, key));
        }

        let is_top_level_key = indent == 0 && is_key_line;

        if is_top_level_key && !current_chunk.is_empty() && current_chunk.len() > 50 {
            let context = format_yaml_path(&key_stack[..key_stack.len().saturating_sub(1)]);
            chunks.push(
                ChunkResult::new(std::mem::take(&mut current_chunk))
                    .with_context(context)
                    .with_boundary(true),
            );
        }

        current_chunk.push_str(&line_with_newline);
    }

    if !current_chunk.is_empty() {
        let context = format_yaml_path(&key_stack);
        chunks.push(
            ChunkResult::new(current_chunk)
                .with_context(context)
                .with_boundary(!key_stack.is_empty()),
        );
    }

    if chunks.is_empty() {
        chunks.push(ChunkResult::new(content.to_string()));
    }

    chunks
}

fn format_yaml_path(stack: &[(usize, String)]) -> Option<String> {
    if stack.is_empty() {
        None
    } else {
        Some(
            stack
                .iter()
                .map(|(_, k)| k.as_str())
                .collect::<Vec<_>>()
                .join("."),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_small_content_no_chunking() {
        let content = "Small content";
        let chunks = chunk_content(content, ContentType::Text, &ChunkingConfig::default());
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].content, content);
    }

    #[test]
    fn test_text_chunking() {
        let content = "a".repeat(2000);
        let config = ChunkingConfig {
            min_chunk_threshold: 1000,
            max_chunk_size: 500,
            min_chunk_size: 100,
            chunk_overlap: 100,
        };
        let chunks = chunk_content(&content, ContentType::Text, &config);
        assert!(chunks.len() > 1);
        for chunk in &chunks {
            assert!(chunk.content.len() <= config.max_chunk_size + config.chunk_overlap + 100);
        }
    }

    #[test]
    fn test_markdown_splits_by_headers_first() {
        let content = "# H1\nShort content here.\n\n# H2\nAlso short content.";
        let config = ChunkingConfig {
            min_chunk_threshold: 10,
            max_chunk_size: 1000,
            min_chunk_size: 10,
            chunk_overlap: 0,
        };
        let chunks = chunk_content(content, ContentType::Markdown, &config);
        assert_eq!(chunks.len(), 2);
        assert!(chunks[0].content.contains("# H1"));
        assert!(chunks[1].content.contains("# H2"));
    }

    #[test]
    fn test_header_path_context() {
        let content = "# Main\n\n## Sub\n\nContent here\n\n### Detail\n\nMore content";
        let config = ChunkingConfig {
            min_chunk_threshold: 10,
            max_chunk_size: 1000,
            min_chunk_size: 10,
            chunk_overlap: 0,
        };
        let chunks = chunk_content(content, ContentType::Markdown, &config);
        let detail_chunk = chunks.iter().find(|c| c.content.contains("### Detail"));
        let ctx = detail_chunk.unwrap().context.as_ref().unwrap();
        assert!(ctx.contains("# Main"));
        assert!(ctx.contains("## Sub"));
        assert!(ctx.contains("### Detail"));
    }

    #[test]
    fn test_code_context_multibyte_no_panic() {
        let line = format!("fn {}()", "日本語".repeat(25));
        let ctx = extract_code_context(&line);
        assert!(ctx.starts_with("fn "));

        let struct_line = format!("struct {} {{}}", "äöü".repeat(30));
        let ctx2 = extract_code_context(&struct_line);
        assert!(ctx2.starts_with("struct "));
    }

    #[test]
    fn test_chunk_content_threshold_uses_chars_not_bytes() {
        let content: String = "😀".repeat(999);
        let chunks = chunk_content(&content, ContentType::Text, &ChunkingConfig::default());
        assert_eq!(chunks.len(), 1);
    }

    #[test]
    fn test_split_by_chars_multibyte_no_panic() {
        let content: String = "日".repeat(2000);
        let chunks = split_by_chars(&content, 500, None, 50);
        assert!(!chunks.is_empty());
        for chunk in &chunks {
            assert!(!chunk.content.is_empty());
        }
    }

    #[test]
    fn test_json_and_yaml_chunking() {
        let json = serde_json::json!({
            "key1": "a".repeat(300),
            "key2": "b".repeat(300),
            "key3": "c".repeat(300),
        })
        .to_string();
        let config = ChunkingConfig {
            min_chunk_threshold: 100,
            max_chunk_size: 400,
            min_chunk_size: 50,
            chunk_overlap: 50,
        };
        assert!(!chunk_content(&json, ContentType::Json, &config).is_empty());

        let yaml = "server:\n  host: localhost\n  port: 8080\ndatabase:\n  host: db.local\n";
        let yaml_cfg = ChunkingConfig {
            min_chunk_threshold: 10,
            max_chunk_size: 1000,
            min_chunk_size: 10,
            chunk_overlap: 0,
        };
        assert!(!chunk_content(yaml, ContentType::Yaml, &yaml_cfg).is_empty());
    }
}
