use reflex_mcp_stdio::bm25::{
    compute_batch_extract_window_budget, select_bm25_judge_snippets, select_bm25_window,
};

#[test]
fn caps_parallel_batch_window_budget_to_16k_total_with_8k_max_and_2500_floor() {
    assert_eq!(compute_batch_extract_window_budget(1), 8000);
    assert_eq!(compute_batch_extract_window_budget(2), 8000);
    assert_eq!(compute_batch_extract_window_budget(4), 4000);
    assert_eq!(compute_batch_extract_window_budget(6), 2666);
    assert_eq!(compute_batch_extract_window_budget(8), 2500);
}

#[test]
fn selects_disjoint_windows_by_term_coverage_and_secondary_peak_ratio() {
    let short_doc = "# Summary\nMedian household income in Idaho was $74,942 in 2023.";
    let short_res = select_bm25_window(
        short_doc,
        Some("Idaho median household income 2023"),
        8000,
        None,
    );
    assert!(!short_res.windowed);
    assert_eq!(short_res.content, short_doc);

    let multi_facet_filing = [
        "# Form 10-K Cover Page\nRegistrant: Example Therapeutics, Inc.",
        &"Boilerplate risk factors text. ".repeat(600),
        "## Consolidated Statements of Operations\nResearch and development share-based compensation was $18.4 million in FY2024.",
        &"Unrelated lease commitments and legal proceedings text. ".repeat(700),
        "## Note 11 — Patent Exclusivity Schedule\nFDA Orange Book exclusivity expires on November 14, 2031 under NDA 214890.",
        &"Exhibits and signatures footer. ".repeat(400),
    ]
    .join("\n\n");
    let multi_facet_query =
        "share-based compensation FY2024 and FDA Orange Book exclusivity expires NDA 214890";

    // Uncovered substantive query terms in distant section -> unlocks 2 windows at the default ratio
    let multi = select_bm25_window(&multi_facet_filing, Some(multi_facet_query), 6000, None);
    assert!(multi.windowed);
    assert!(multi.content.chars().count() <= 6000);
    assert_eq!(multi.content.matches("...[window #").count(), 2);
    assert!(multi.content.contains("$18.4 million"));
    assert!(multi.content.contains("November 14, 2031"));

    // 4+ URL batch budget (4000 < 4500) -> always single window
    let batch4_res = select_bm25_window(
        &multi_facet_filing,
        Some(multi_facet_query),
        4000,
        Some(0.45),
    );
    assert_eq!(batch4_res.content.matches("...[window #").count(), 1);

    // Nearby complementary peaks within single-window reach -> single contiguous window even at a lower ratio
    let nearby_peaks_doc = [
        "# Form 10-K Cover Page\nRegistrant: Example Therapeutics, Inc.",
        &"Boilerplate risk factors text. ".repeat(500),
        "## Consolidated Statements of Operations\nResearch and development share-based compensation was $18.4 million in FY2024.",
        &"Brief transition paragraph. ".repeat(35),
        "## Note 11 — Patent Exclusivity Schedule\nFDA Orange Book exclusivity expires on November 14, 2031 under NDA 214890.",
        &"Exhibits and signatures footer. ".repeat(500),
    ]
    .join("\n\n");
    let nearby = select_bm25_window(&nearby_peaks_doc, Some(multi_facet_query), 6500, Some(0.45));
    assert!(nearby.windowed);
    assert_eq!(nearby.content.matches("...[window #").count(), 1);
    assert!(nearby.content.contains("$18.4 million"));
    assert!(nearby.content.contains("November 14, 2031"));

    // Primary window already covers 100% of query terms, moderate distant echo (~0.50x score):
    // single window at 0.58, dual window at 0.45
    let covered_primary_doc = [
        "# Annual Semiconductor Report\nOverview of lithography operations.",
        &"General facility and supply chain commentary. ".repeat(600),
        "## Segment Gross Margin\nFY2024 lithography gross margin was 64.2% driven by EUV system shipments. FY2024 lithography gross margin EUV system.",
        &"Unrelated corporate governance and audit disclosures. ".repeat(700),
        "## Appendix Footnote\nHistorical FY2024 lithography gross margin EUV summary.",
        &"Closing signatures. ".repeat(400),
    ]
    .join("\n\n");
    let single_facet_query = "FY2024 lithography gross margin EUV system";

    let default_peak =
        select_bm25_window(&covered_primary_doc, Some(single_facet_query), 6000, None);
    assert_eq!(default_peak.content.matches("...[window #").count(), 1);
    assert!(default_peak.content.contains("64.2%"));

    let lower_peak = select_bm25_window(
        &covered_primary_doc,
        Some(single_facet_query),
        6000,
        Some(0.45),
    );
    assert_eq!(lower_peak.content.matches("...[window #").count(), 2);
    assert!(lower_peak.content.contains("64.2%"));
    assert!(lower_peak.content.contains("Appendix Footnote"));

    let judge_snip = select_bm25_judge_snippets(
        &multi_facet_filing,
        Some("FDA Orange Book exclusivity expires NDA 214890"),
        220,
        680,
    );
    assert!(judge_snip.lead.chars().count() <= 220);
    assert!(judge_snip.matched_window.chars().count() <= 680);
    assert!(judge_snip.matched_window.contains("November 14, 2031"));
}
