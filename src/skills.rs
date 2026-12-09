//! Sans-I/O embedded `you-calibrate` skill catalog (`skill://you-calibrate/SKILL.md` and references)
//! shared across `libreflex_search` FFI, non-MCP SDK integrations, and SEP-2640 MCP servers.

use serde::{Deserialize, Serialize};

pub const SKILL_MD_URI: &str = "skill://you-calibrate/SKILL.md";
pub const SKILL_ROOT_URI: &str = "skill://you-calibrate";
pub const SKILL_REFS_URI: &str = "skill://you-calibrate/references";
pub const TEMPLATE_URI: &str = "skill://you-calibrate/references/eval-and-grader-template.md";
pub const PRESETS_URI: &str = "skill://you-calibrate/references/adapter-presets.md";

pub const SKILL_MD_CONTENT: &str = include_str!("../skills/you-calibrate/SKILL.md");
pub const TEMPLATE_MD_CONTENT: &str =
    include_str!("../skills/you-calibrate/references/eval-and-grader-template.md");
pub const PRESETS_MD_CONTENT: &str =
    include_str!("../skills/you-calibrate/references/adapter-presets.md");

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedSkillFrontmatter {
    pub name: String,
    pub description: String,
    pub extra: Vec<(String, String)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillFileDescriptor {
    pub uri: &'static str,
    pub name: &'static str,
    pub mime_type: &'static str,
    pub content: &'static str,
}

pub fn parse_skill_frontmatter(md: &str) -> ParsedSkillFrontmatter {
    let mut name = String::new();
    let mut description = String::new();
    let mut extra: Vec<(String, String)> = Vec::new();

    if let Some(rest) = md.strip_prefix("---\n")
        && let Some((yaml, _)) = rest.split_once("\n---\n")
    {
        for line in yaml.lines() {
            let Some((k, v)) = line.split_once(':') else {
                continue;
            };
            let key = k.trim();
            let val = v.trim().trim_matches('"').to_string();
            match key {
                "name" => name = val,
                "description" => description = val,
                other if !other.is_empty() => extra.push((other.to_string(), val)),
                _ => {}
            }
        }
    }

    ParsedSkillFrontmatter {
        name,
        description,
        extra,
    }
}

pub fn you_calibrate_skill_files() -> Vec<SkillFileDescriptor> {
    vec![
        SkillFileDescriptor {
            uri: SKILL_MD_URI,
            name: "SKILL.md",
            mime_type: "text/markdown",
            content: SKILL_MD_CONTENT,
        },
        SkillFileDescriptor {
            uri: PRESETS_URI,
            name: "adapter-presets.md",
            mime_type: "text/markdown",
            content: PRESETS_MD_CONTENT,
        },
        SkillFileDescriptor {
            uri: TEMPLATE_URI,
            name: "eval-and-grader-template.md",
            mime_type: "text/markdown",
            content: TEMPLATE_MD_CONTENT,
        },
    ]
}

pub fn read_skill_file(uri: &str) -> Option<&'static str> {
    match uri {
        SKILL_MD_URI => Some(SKILL_MD_CONTENT),
        TEMPLATE_URI => Some(TEMPLATE_MD_CONTENT),
        PRESETS_URI => Some(PRESETS_MD_CONTENT),
        _ => None,
    }
}
