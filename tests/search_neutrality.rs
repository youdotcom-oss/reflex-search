use reflex_search::tool_specs::{ToolProjection, project_tool_contracts};

#[test]
fn tool_instructions_do_not_seed_source_hosts() {
    for tool in project_tool_contracts(ToolProjection::Mcp, false)
        .as_array()
        .unwrap()
    {
        for word in tool["description"]
            .as_str()
            .unwrap()
            .split(|c: char| !c.is_ascii_alphanumeric() && !matches!(c, '.' | '-' | '_'))
        {
            if let Some((host, suffix)) = word.trim_end_matches('.').rsplit_once('.') {
                assert!(
                    host.is_empty() || !suffix.chars().all(|c| c.is_ascii_alphabetic()),
                    "literal host in guidance: {word}"
                );
            }
        }
    }
}
