"""Validated project settings with explicit environment overrides."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath, PureWindowsPath

from agi_agent_runtime import ReasoningTier
from agi_contracts import AgentProfile
import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator


class OllamaSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: str = "http://127.0.0.1:11434"
    model: str = ""
    timeout_seconds: float = Field(default=30, ge=0.1, le=120)
    max_retries: int = Field(default=1, ge=0, le=3)
    temperature: float = Field(default=0, ge=0, le=2)
    max_tokens: int = Field(default=2048, ge=1, le=8192)
    # Sent as Ollama's num_ctx. Without it Ollama uses its own default (often 4,096 tokens)
    # and silently cuts off the start of any longer prompt, evidence included.
    context_tokens: int | None = Field(default=8192, ge=512, le=131_072)
    # How long the model stays loaded between questions ("30m", "2h", "-1" = until Ollama
    # stops). Reloading a 9B model costs several seconds on the first question after a pause.
    keep_alive: str | None = Field(default="30m", pattern=r"^(-1|0|\d{1,4}(s|m|h))$")


class RetrievalSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    # An installed Ollama embedding model (e.g. nomic-embed-text) adds meaning-based
    # ranking to document search, so reworded questions still find their passage.
    # None keeps keyword-only search. Models are never pulled automatically.
    embedding_model: str | None = None


class PlanningSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    # True: a question needing only a document search skips the model's planning call
    # (the host plans "search the question, then answer"), saving one model call.
    host_plan_search_questions: bool = False
    # True: a calculation over several document facts ("the total cost of the order") is
    # composed from named blanks, each found, checked and computed separately.
    compose_calculations: bool = False
    # True: an answer that fails its checks gets one more route (a wider reading of the best
    # passages, a search for the question's key names) before passages are shown instead.
    try_alternatives: bool = False


class WebSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    # Off unless the config turns it on; the agent profile must also allow web_search.
    enabled: bool = False
    # Read from BRAVE_SEARCH_API_KEY (the environment, or this project's .env file).
    api_key: SecretStr | None = None
    results_per_search: int = Field(default=5, ge=1, le=10)
    # Paid searches: at most this many per question, and per calendar day.
    max_searches_per_question: int = Field(default=2, ge=1, le=10)
    max_searches_per_day: int = Field(default=100, ge=1, le=5000)
    timeout_seconds: float = Field(default=10, ge=1, le=30)


class MemorySettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    # Off unless the config turns it on; the agent profile must also allow memory_recall.
    enabled: bool = False
    # Remembered passages offered per question, and how long a web result stays usable.
    max_passages: int = Field(default=8, ge=1, le=24)
    max_web_age_days: int = Field(default=30, ge=1, le=3650)


class RunPodSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    api_key: SecretStr | None = None
    endpoint_id: str = ""
    base_url: str | None = None
    model: str = "qwen3-32b-awq"
    timeout_seconds: float = Field(default=300, ge=1, le=600)
    max_retries: int = Field(default=1, ge=0, le=3)
    temperature: float = Field(default=0.1, ge=0, le=2)
    max_tokens: int = Field(default=1200, ge=1, le=8192)


class ProjectSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())

    environment: str = "development"
    workspace_root: Path
    runtime_root: Path
    profile_path: Path
    document_roots: tuple[Path, ...] = Field(min_length=1, max_length=16)
    model_provider: str = "ollama"
    reasoning_tier: ReasoningTier = ReasoningTier.STANDARD
    ollama: OllamaSettings
    runpod: RunPodSettings = Field(default_factory=RunPodSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    planning: PlanningSettings = Field(default_factory=PlanningSettings)
    web: WebSettings = Field(default_factory=WebSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)

    @field_validator("model_provider")
    @classmethod
    def validate_provider(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"ollama", "runpod"}:
            raise ValueError("MODEL_PROVIDER must be either 'ollama' or 'runpod'")
        return normalized

    @field_validator("reasoning_tier", mode="before")
    @classmethod
    def normalize_reasoning_tier(cls, value: object) -> str:
        return str(value).strip().lower()

    @field_validator("workspace_root", "runtime_root", "profile_path", mode="before")
    @classmethod
    def normalize_path(cls, value: object) -> Path:
        return Path(str(value)).expanduser().resolve()

    @field_validator("document_roots", mode="before")
    @classmethod
    def normalize_roots(cls, value: object) -> tuple[Path, ...]:
        if isinstance(value, (str, bytes)):
            raise ValueError("document_roots must be a list")
        return tuple(Path(str(item)).expanduser().resolve() for item in value)

    @model_validator(mode="after")
    def validate_storage_and_inputs(self) -> "ProjectSettings":
        if _is_within(self.runtime_root, self.workspace_root):
            raise ValueError("runtime_root must remain outside the source workspace")
        if not self.profile_path.is_file():
            raise ValueError("profile_path must identify an existing profile")
        for root in self.document_roots:
            if not root.is_dir():
                raise ValueError(f"document root is unavailable: {root}")
            if not _is_within(root, self.workspace_root):
                raise ValueError("v1 document roots must be versioned workspace fixtures")
        return self


def load_settings(config_path: str | Path | None = None) -> ProjectSettings:
    project_root = Path(__file__).resolve().parents[2]
    workspace_root = project_root.parents[1]
    path = (
        Path(config_path).expanduser().resolve()
        if config_path is not None
        else project_root / "configs" / "development.yaml"
    )
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("project configuration must be a mapping")
    raw["workspace_root"] = workspace_root
    # Tracked configs name paths relative to the workspace, so a clone works wherever it lives.
    if "profile_path" in raw:
        raw["profile_path"] = workspace_path(raw["profile_path"], workspace_root)
    if isinstance(raw.get("document_roots"), list):
        raw["document_roots"] = [workspace_path(root, workspace_root) for root in raw["document_roots"]]
    raw["runtime_root"] = (
        workspace_path(raw["runtime_root"], workspace_root)
        if raw.get("runtime_root")
        else default_runtime_root(workspace_root)
    )

    ollama = dict(raw.get("ollama") or {})
    if "OLLAMA_BASE_URL" in os.environ:
        ollama["base_url"] = os.environ["OLLAMA_BASE_URL"]
    if "OLLAMA_MODEL" in os.environ:
        ollama["model"] = os.environ["OLLAMA_MODEL"]
    raw["ollama"] = ollama
    if "MODEL_PROVIDER" in os.environ:
        raw["model_provider"] = os.environ["MODEL_PROVIDER"]
    if "AGI_REASONING_TIER" in os.environ:
        raw["reasoning_tier"] = os.environ["AGI_REASONING_TIER"]
    runpod = dict(raw.get("runpod") or {})
    environment_fields = {
        "RUNPOD_API_KEY": "api_key",
        "RUNPOD_ENDPOINT_ID": "endpoint_id",
        "RUNPOD_BASE_URL": "base_url",
        "RUNPOD_MODEL": "model",
        "RUNPOD_TIMEOUT_SECONDS": "timeout_seconds",
        "RUNPOD_MAX_RETRIES": "max_retries",
        "RUNPOD_TEMPERATURE": "temperature",
        "RUNPOD_MAX_TOKENS": "max_tokens",
    }
    for environment_name, field_name in environment_fields.items():
        if environment_name in os.environ:
            runpod[field_name] = os.environ[environment_name]
    raw["runpod"] = runpod
    web = dict(raw.get("web") or {})
    brave_key = os.environ.get("BRAVE_SEARCH_API_KEY") or read_env_file(project_root / ".env").get(
        "BRAVE_SEARCH_API_KEY"
    )
    if brave_key:
        web["api_key"] = brave_key
    raw["web"] = web
    if "AGI_RUNTIME_ROOT" in os.environ:
        raw["runtime_root"] = os.environ["AGI_RUNTIME_ROOT"]
    if "AGI_DOCUMENT_ROOT" in os.environ:
        raw["document_roots"] = [os.environ["AGI_DOCUMENT_ROOT"]]
    return ProjectSettings.model_validate(raw)


def workspace_path(value: object, workspace_root: Path) -> Path:
    """A path from a tracked file: absolute as written, otherwise relative to the workspace."""

    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else workspace_root / path


def default_runtime_root(workspace_root: Path) -> Path:
    """Where logs and caches go when no config names it: AGI_RUNTIME_ROOT, else a sibling.

    The sibling of C:\\AGI is C:\\AGI_Runtime; of ~/src/AGI, ~/src/AGI_Runtime. It is never
    inside the workspace, which holds only versioned files.
    """

    configured = os.environ.get("AGI_RUNTIME_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    return (workspace_root.parent / f"{workspace_root.name}_Runtime").resolve()


def load_profile(path: Path, workspace_root: Path) -> AgentProfile:
    """An agent profile, with document roots written relative to the workspace made absolute.

    The contract still sees only absolute roots: relative ones are resolved here, against
    the workspace, never against whatever folder the program was started from.
    """

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("agent profile must be a mapping")
    roots = raw.get("allowed_document_roots")
    if isinstance(roots, list):
        raw["allowed_document_roots"] = [
            str(workspace_path(root, workspace_root).resolve())
            if isinstance(root, str) and not _is_absolute_anywhere(root)
            else root
            for root in roots
        ]
    return AgentProfile.model_validate(raw)


def _is_absolute_anywhere(text: str) -> bool:
    # "C:\..." on Linux, or "/srv/..." on Windows, is still meant as absolute: leave it to
    # the contract (and the root-match check) rather than gluing it onto the workspace.
    return PureWindowsPath(text).is_absolute() or PurePosixPath(text).is_absolute() or text.startswith(("\\", "/"))


def read_env_file(path: Path) -> dict[str, str]:
    """KEY=value lines from a local .env file (missing file: nothing). Values are not logged."""

    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError:
        return {}
    values: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and value:
            values[key] = value
    return values


def _is_within(candidate: Path, root: Path) -> bool:
    candidate_text = os.path.normcase(os.path.abspath(candidate))
    root_text = os.path.normcase(os.path.abspath(root))
    try:
        return os.path.commonpath((candidate_text, root_text)) == root_text
    except ValueError:
        return False
