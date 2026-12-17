//! Thin `rmcp::model` SEP-2640 projection over `reflex_search::skills`.

use reflex_search::skills::{
    SKILL_MD_URI, SKILL_REFS_URI, SKILL_ROOT_URI, SkillFileDescriptor, WEB_ROOT_URI, WEB_SKILL,
    parse_skill_frontmatter, skill_files, you_calibrate_skill_files,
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
    build_skill(&you_calibrate_skill_files())
}

fn build_skill(files: &[SkillFileDescriptor]) -> Skill {
    let entry = &files[0];
    let parsed = parse_skill_frontmatter(entry.content);
    let mut fm = SkillFrontmatter::new(parsed.name, parsed.description);
    for (k, v) in parsed.extra {
        fm = fm.with_field(k, json!(v));
    }
    let files = files
        .iter()
        .map(|f| SkillResource::from_bytes(f.uri, f.content.as_bytes()))
        .collect();
    let skill = Skill::new(entry.uri, fm, SkillResources::Files(files));
    skill
        .validate()
        .expect("embedded skill must satisfy SEP-2640 invariants");
    skill
}

pub fn list_reflex_skills() -> ListSkillsResult {
    ListSkillsResult::with_all_items(vec![build_you_calibrate_skill(), build_skill(&[WEB_SKILL])])
}

pub fn get_reflex_skill(uri: &str) -> Result<GetSkillResult, McpError> {
    list_reflex_skills()
        .skills
        .into_iter()
        .find(|s| s.uri == uri)
        .map(GetSkillResult::new)
        .ok_or_else(|| McpError::invalid_params(format!("Unknown skill URI '{uri}'"), None))
}

pub fn skill_listed_resources() -> Vec<Resource> {
    skill_files()
        .filter(|file| file.name == "SKILL.md")
        .map(|file| {
            let fm = parse_skill_frontmatter(file.content);
            Resource::new(file.uri, fm.name.clone())
                .with_title(format!("{} Skill (SEP-2640)", fm.name))
                .with_description(fm.description)
                .with_mime_type(file.mime_type)
        })
        .collect()
}

pub fn read_reflex_skill_resource(uri: &str) -> Option<ReadResourceResult> {
    let f = skill_files().find(|f| f.uri == uri)?;
    Some(ReadResourceResult::new(vec![
        ResourceContents::text(f.content, uri).with_mime_type(f.mime_type),
    ]))
}

pub fn read_reflex_skill_directory(uri: &str) -> Result<ReadResourceDirectoryResult, McpError> {
    match uri {
        WEB_ROOT_URI => Ok(ReadResourceDirectoryResult::with_all_items(vec![
            Resource::new(WEB_SKILL.uri, WEB_SKILL.name).with_mime_type(WEB_SKILL.mime_type),
        ])),
        SKILL_ROOT_URI => Ok(ReadResourceDirectoryResult::with_all_items(vec![
            Resource::new(SKILL_MD_URI, "SKILL.md").with_mime_type("text/markdown"),
            Resource::new(SKILL_REFS_URI, "references").with_mime_type(DIRECTORY_MIME_TYPE),
            Resource::new("skill://you-calibrate/scripts", "scripts")
                .with_mime_type(DIRECTORY_MIME_TYPE),
        ])),
        SKILL_REFS_URI | "skill://you-calibrate/scripts" => {
            Ok(ReadResourceDirectoryResult::with_all_items(
                you_calibrate_skill_files()
                    .into_iter()
                    .filter(|f| f.uri.starts_with(uri))
                    .map(|f| Resource::new(f.uri, f.name).with_mime_type(f.mime_type))
                    .collect(),
            ))
        }
        _ => Err(McpError::invalid_params(
            format!("Not a skill directory URI: '{uri}'"),
            None,
        )),
    }
}
