//! Thin `rmcp::model` SEP-2640 projection over `reflex_search::skills`.

use reflex_search::skills::{
    PRESETS_MD_CONTENT, PRESETS_URI, SKILL_MD_CONTENT, SKILL_MD_URI, SKILL_REFS_URI,
    SKILL_ROOT_URI, TEMPLATE_MD_CONTENT, TEMPLATE_URI, parse_skill_frontmatter, read_skill_file,
};
use rmcp::{
    ErrorData as McpError,
    model::{
        DIRECTORY_MIME_TYPE, GetSkillResult, ListSkillsResult, ReadResourceDirectoryResult,
        ReadResourceResult, Resource, ResourceContents, Skill, SkillFrontmatter, SkillResource,
        SkillResources,
    },
};
use serde_json::json;

pub fn build_you_calibrate_skill() -> Skill {
    let parsed = parse_skill_frontmatter(SKILL_MD_CONTENT);
    let mut fm = SkillFrontmatter::new(parsed.name, parsed.description);
    for (k, v) in parsed.extra {
        fm = fm.with_field(k, json!(v));
    }
    let files = vec![
        SkillResource::from_bytes(SKILL_MD_URI, SKILL_MD_CONTENT.as_bytes()),
        SkillResource::from_bytes(PRESETS_URI, PRESETS_MD_CONTENT.as_bytes()),
        SkillResource::from_bytes(TEMPLATE_URI, TEMPLATE_MD_CONTENT.as_bytes()),
    ];
    let skill = Skill::new(SKILL_MD_URI, fm, SkillResources::Files(files));
    skill
        .validate()
        .expect("embedded you-calibrate skill must satisfy SEP-2640 invariants");
    skill
}

pub fn list_reflex_skills() -> ListSkillsResult {
    ListSkillsResult::with_all_items(vec![build_you_calibrate_skill()])
}

pub fn get_reflex_skill(uri: &str) -> Result<GetSkillResult, McpError> {
    let sk = build_you_calibrate_skill();
    if uri == sk.uri {
        Ok(GetSkillResult::new(sk))
    } else {
        Err(McpError::invalid_params(
            format!("Unknown skill URI '{uri}'"),
            None,
        ))
    }
}

pub fn skill_listed_resources() -> Vec<Resource> {
    let sk = build_you_calibrate_skill();
    vec![
        Resource::new(SKILL_MD_URI, "you-calibrate")
            .with_title("you-calibrate Skill (SEP-2640)")
            .with_description(sk.frontmatter.description)
            .with_mime_type("text/markdown"),
    ]
}

pub fn read_reflex_skill_resource(uri: &str) -> Option<ReadResourceResult> {
    let content = read_skill_file(uri)?;
    Some(ReadResourceResult::new(vec![
        ResourceContents::text(content, uri).with_mime_type("text/markdown"),
    ]))
}

pub fn read_reflex_skill_directory(uri: &str) -> Result<ReadResourceDirectoryResult, McpError> {
    match uri {
        SKILL_ROOT_URI => Ok(ReadResourceDirectoryResult::with_all_items(vec![
            Resource::new(SKILL_MD_URI, "SKILL.md").with_mime_type("text/markdown"),
            Resource::new(SKILL_REFS_URI, "references").with_mime_type(DIRECTORY_MIME_TYPE),
        ])),
        SKILL_REFS_URI => Ok(ReadResourceDirectoryResult::with_all_items(vec![
            Resource::new(PRESETS_URI, "adapter-presets.md").with_mime_type("text/markdown"),
            Resource::new(TEMPLATE_URI, "eval-and-grader-template.md")
                .with_mime_type("text/markdown"),
        ])),
        _ => Err(McpError::invalid_params(
            format!("Not a skill directory URI: '{uri}'"),
            None,
        )),
    }
}
