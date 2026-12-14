// Wire and storage types for the media side of Studio: providers, jobs and the request a
// job carries into an adapter.
//
// Two shapes exist for a provider on purpose. `MediaProvider` holds the API key and never
// leaves Rust; `MediaProviderView` replaces it with `has_key`, exactly like `ProfileView`.

use serde::{Deserialize, Serialize};

/// What a provider can produce.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    Image,
    Video,
    Both,
}

impl Capability {
    pub fn parse(value: &str) -> Self {
        match value {
            "video" => Self::Video,
            "both" => Self::Both,
            _ => Self::Image,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
            Self::Both => "both",
        }
    }

    pub fn serves(self, kind: MediaKind) -> bool {
        match self {
            Self::Image => kind == MediaKind::Image,
            Self::Video => kind == MediaKind::Video,
            Self::Both => true,
        }
    }
}

/// How a provider is driven.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Adapter {
    OpenAiImages,
    ComfyUi,
    AsyncVideoHttp,
    LocalSdCli,
}

impl Adapter {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "openai_images" => Some(Self::OpenAiImages),
            "comfyui" => Some(Self::ComfyUi),
            "async_video_http" => Some(Self::AsyncVideoHttp),
            "local_sd_cli" => Some(Self::LocalSdCli),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenAiImages => "openai_images",
            Self::ComfyUi => "comfyui",
            Self::AsyncVideoHttp => "async_video_http",
            Self::LocalSdCli => "local_sd_cli",
        }
    }

    /// Which capability the adapter can actually deliver; the UI uses this to warn early.
    pub fn default_capability(self) -> Capability {
        match self {
            Self::OpenAiImages => Capability::Image,
            Self::ComfyUi => Capability::Both,
            Self::AsyncVideoHttp => Capability::Video,
            Self::LocalSdCli => Capability::Image,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaKind {
    Image,
    Video,
}

impl MediaKind {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "image" => Some(Self::Image),
            "video" => Some(Self::Video),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    Running,
    Done,
    Failed,
    Canceled,
}

impl JobStatus {
    pub fn parse(value: &str) -> Self {
        match value {
            "running" => Self::Running,
            "done" => Self::Done,
            "failed" => Self::Failed,
            "canceled" => Self::Canceled,
            _ => Self::Queued,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Done => "done",
            Self::Failed => "failed",
            Self::Canceled => "canceled",
        }
    }

    pub fn terminal(self) -> bool {
        matches!(self, Self::Done | Self::Failed | Self::Canceled)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MediaProvider {
    pub id: String,
    pub name: String,
    pub capability: Capability,
    pub adapter: Adapter,
    pub base_url: String,
    /// Never serialised: the webview only ever sees `has_key`.
    #[serde(skip_serializing)]
    pub api_key: String,
    pub model: String,
    pub workflow_json: String,
    pub binary_path: String,
    pub extra_json: String,
    pub enabled: bool,
    pub is_default_image: bool,
    pub is_default_video: bool,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Clone, Debug, Serialize)]
pub struct MediaProviderView {
    pub id: String,
    pub name: String,
    pub capability: Capability,
    pub adapter: Adapter,
    pub base_url: String,
    pub model: String,
    pub has_key: bool,
    pub has_workflow: bool,
    pub binary_path: String,
    pub extra_json: String,
    pub enabled: bool,
    pub is_default_image: bool,
    pub is_default_video: bool,
    pub created_at: i64,
    pub updated_at: i64,
}

impl From<MediaProvider> for MediaProviderView {
    fn from(p: MediaProvider) -> Self {
        Self {
            id: p.id,
            name: p.name,
            capability: p.capability,
            adapter: p.adapter,
            base_url: p.base_url,
            model: p.model,
            has_key: !p.api_key.is_empty(),
            has_workflow: !p.workflow_json.trim().is_empty(),
            binary_path: p.binary_path,
            extra_json: p.extra_json,
            enabled: p.enabled,
            is_default_image: p.is_default_image,
            is_default_video: p.is_default_video,
            created_at: p.created_at,
            updated_at: p.updated_at,
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MediaProviderInput {
    pub id: Option<String>,
    pub name: String,
    #[serde(default)]
    pub capability: Option<String>,
    pub adapter: String,
    #[serde(default)]
    pub base_url: Option<String>,
    /// `None` keeps the stored key so the dialog can save without echoing it.
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub workflow_json: Option<String>,
    #[serde(default)]
    pub binary_path: Option<String>,
    #[serde(default)]
    pub extra_json: Option<String>,
    #[serde(default)]
    pub enabled: Option<bool>,
    #[serde(default)]
    pub is_default_image: Option<bool>,
    #[serde(default)]
    pub is_default_video: Option<bool>,
}

#[derive(Clone, Debug, Serialize)]
pub struct MediaJob {
    pub id: String,
    pub session_id: String,
    pub turn_id: String,
    pub provider_id: String,
    pub kind: MediaKind,
    pub prompt: String,
    pub params_json: String,
    pub status: JobStatus,
    pub progress: u8,
    pub output_rel_path: String,
    pub output_mime: String,
    pub error: String,
    pub created_at: i64,
    pub updated_at: i64,
}

/// A concrete generation request, decoded from the tool call or the dialog.
#[derive(Clone, Debug)]
pub struct MediaRequest {
    pub kind: MediaKind,
    pub prompt: String,
    pub negative_prompt: String,
    pub width: u32,
    pub height: u32,
    pub seed: i64,
    pub frames: u32,
    pub duration_sec: u32,
}

impl MediaRequest {
    pub fn defaults(kind: MediaKind, prompt: impl Into<String>) -> Self {
        let (width, height) = match kind {
            MediaKind::Image => (1024, 1024),
            MediaKind::Video => (832, 480),
        };
        Self {
            kind,
            prompt: prompt.into(),
            negative_prompt: String::new(),
            width,
            height,
            seed: -1,
            frames: if kind == MediaKind::Video { 49 } else { 0 },
            duration_sec: if kind == MediaKind::Video { 4 } else { 0 },
        }
    }

    /// Clamp whatever the model asked for into ranges an adapter can honour.
    pub fn sanitized(mut self) -> Self {
        self.width = self.width.clamp(64, 4096);
        self.height = self.height.clamp(64, 4096);
        self.frames = self.frames.clamp(0, 600);
        self.duration_sec = self.duration_sec.clamp(0, 120);
        if self.prompt.len() > 4_000 {
            self.prompt = self.prompt.chars().take(4_000).collect();
        }
        self
    }

    pub fn params_json(&self) -> String {
        serde_json::json!({
            "width": self.width,
            "height": self.height,
            "seed": self.seed,
            "negative_prompt": self.negative_prompt,
            "frames": self.frames,
            "duration_sec": self.duration_sec,
        })
        .to_string()
    }
}

/// What an adapter produced. Bytes, not a path: the job engine owns naming, the output
/// directory and the file permissions, so every adapter lands in the same sandbox.
#[derive(Clone, Debug)]
pub struct MediaOutput {
    pub bytes: Vec<u8>,
    pub mime: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct MediaTestReport {
    pub ok: bool,
    pub adapter: String,
    pub detail: String,
    pub latency_ms: u64,
    pub error: String,
}
