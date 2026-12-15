// Static per-turn preparation shared by the agent loop and the context inspector:
// system prompt + skills/conventions index, tool schemas, volatile tail context and
// explicit skill bodies. Keeping this in one place makes the inspector measure the
// exact wire the next turn would send.

use std::sync::Arc;

use serde_json::Value;

use crate::agent::Agent;
use crate::agent_policy::build_system;
use crate::models::{Profile, Session};
use crate::tools::{self, ToolCtx};

pub(crate) struct TurnPrep {
    pub system: String,
    pub tail_context: String,
    pub explicit_skills: String,
    pub tool_schemas: Vec<Value>,
    pub tool_names: Vec<String>,
    pub notices: Vec<String>,
}

pub(crate) async fn build_turn_prep(
    agent: &Agent,
    session: &Session,
    profile: &Profile,
    context_len: usize,
    ctx: Option<&ToolCtx>,
    slash_skill: Option<&str>,
    skill_names: &[String],
) -> Result<TurnPrep, String> {
    let mut system = build_system(session, profile, context_len);
    system.push_str(&crate::skills::prompt_sections(
        &agent.db,
        agent.store.app_data(),
        &session.workspace_root,
    ));

    let user_turns: i64 = agent
        .db
        .with(|conn| {
            conn.query_row(
                "SELECT COUNT(*) FROM messages WHERE session_id = ?1 AND role = 'user'",
                [session.id.as_str()],
                |row| row.get(0),
            )
        })
        .unwrap_or(1);
    if let Some(ctx) = ctx {
        let listing = tools::fs_tools::snapshot(ctx.workspace.root(), 40);
        if !listing.is_empty() {
            system.push_str(
                "\n\nInternal workspace reference (top-level files for locating paths only). \
                 This section is for internal retrieval and must NEVER be quoted, echoed or \
                 repeated in your reply, and its lines are not tool output:\n",
            );
            system.push_str(&listing);
            system.push_str(
                "End of internal workspace reference. Use list_dir for deeper folders and \
                 read_file to open a file; .pdf is read natively by page.\n",
            );
        }
    }
    let tail_context = String::new();
    if user_turns <= 1 {
        if let Some(ctx) = ctx {
            if let Ok(outcome) = tools::project::project_context(ctx).await {
                if !outcome.output.trim().is_empty() {
                    system.push_str(
                        "\n\nInternal project reference (for orientation only; never quote or repeat this section verbatim):\n",
                    );
                    system.push_str(outcome.output.trim_end());
                    system.push_str("\nEnd of internal project reference.\n");
                }
            }
        }
    }

    let mut tool_schemas = if ctx.is_some() {
        tools::specs(session.permission_mode)
    } else {
        Vec::new()
    };
    let mut tool_names: Vec<String> = if ctx.is_some() {
        tools::names(session.permission_mode)
    } else {
        Vec::new()
    };
    // Skills work without a folder, so pure chat still gets the read-only skill tool.
    if ctx.is_none() {
        tool_schemas.push(crate::skills::tool_spec());
        tool_names.push(tools::LOAD_SKILL.to_string());
    }
    let (media_schemas, media_names) =
        crate::agent_media::specs(&agent.db, session.permission_mode);
    if !media_names.is_empty() {
        tool_schemas.extend(media_schemas);
        tool_names.extend(media_names);
        system.push_str(crate::agent_media::PROMPT_NOTE);
    }
    let mcp_catalog = agent.mcp.catalog(&agent.db, session.permission_mode).await;
    let notices = mcp_catalog.errors.clone();
    if !mcp_catalog.specs.is_empty() {
        tool_schemas.extend(mcp_catalog.specs);
        tool_names.extend(mcp_catalog.names);
        if ctx.is_none() {
            system.push_str(
                "\n- MCP tools listed in this request are available even though no folder is \
                 bound: call them normally.\n",
            );
        }
    }
    let explicit_skills = crate::skills::explicit_skill_text(
        &agent.db,
        agent.store.app_data(),
        &session.workspace_root,
        slash_skill,
        skill_names,
    );
    Ok(TurnPrep {
        system,
        tail_context,
        explicit_skills,
        tool_schemas,
        tool_names,
        notices,
    })
}

/// Build the same document/vision closures the agent uses for the active wire.
pub(crate) struct WireLoaders {
    pub load_image:
        Box<dyn Fn(&crate::attachments::Attachment) -> Option<String> + Send + Sync>,
    pub load_doc:
        Box<dyn Fn(&crate::attachments::Attachment) -> Option<String> + Send + Sync>,
}

pub(crate) fn loaders(agent: &Agent, workspace_root: &str) -> WireLoaders {
    let image_store = agent.store.clone();
    let image_root = workspace_root.to_string();
    let load_image = move |attachment: &crate::attachments::Attachment| {
        attachment.data_url(&image_store, &image_root).ok()
    };
    let doc_store = agent.store.clone();
    let doc_root = workspace_root.to_string();
    let load_doc = move |attachment: &crate::attachments::Attachment| {
        let text = doc_store.text_for(attachment, &doc_root).ok()?;
        if text.is_empty() { None } else { Some(text) }
    };
    WireLoaders {
        load_image: Box::new(load_image),
        load_doc: Box::new(load_doc),
    }
}

/// Make a standalone ToolCtx for read-only context inspection/project snapshot.
pub(crate) fn inspector_ctx(
    agent: &Agent,
    session: &Session,
) -> Result<Option<ToolCtx>, String> {
    if session.workspace_root.trim().is_empty() {
        return Ok(None);
    }
    let workspace = crate::sandbox::Workspace::open(&session.workspace_root)
        .map_err(|e| format!("workspace: {e}"))?;
    Ok(Some(ToolCtx {
        workspace,
        mode: crate::models::PermissionMode::Plan,
        session_id: session.id.clone(),
        turn_id: String::new(),
        todos: Arc::new(std::sync::Mutex::new(Vec::new())),
        db: agent.db.clone(),
        abort: Arc::new(std::sync::atomic::AtomicBool::new(false)),
    }))
}
