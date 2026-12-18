use reflex_search::{
    schemas::PerceivedDifficulty::{Hard, Medium},
    search::compute_recommended_next_difficulty,
    tool_specs::{canonical_extract_contract, canonical_search_contract},
};

#[test]
fn tool_instructions_do_not_seed_source_hosts() {
    for tool in [canonical_search_contract(), canonical_extract_contract()] {
        for word in tool
            .description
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

#[test]
fn follow_up_breadth_uses_structure_not_trigger_words() {
    let breadth = |intent| compute_recommended_next_difficulty(Medium, 1, intent, Some(0.2), 1);
    assert_eq!(breadth("Compare the labels"), breadth("Inspect the labels"));
    assert_eq!(breadth("名札は？ 在庫は？"), Hard);
}
