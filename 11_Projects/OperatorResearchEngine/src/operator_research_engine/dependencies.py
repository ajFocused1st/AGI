"""The sole composition root for concrete adapters, tools, and policies."""

from __future__ import annotations

import re
import threading
from pathlib import Path

from agi_agent_runtime import (
    AgentRuntime,
    AtomicJsonRunStore,
    run_host_precheck,
    get_routing_policy,
)
from agi_knowledge import LibrarySource
from agi_evaluation import RuleBasedEvaluator
from agi_memory import FindingStore, MemoryRecall, MemoryRecallConfig
from agi_ollama import OllamaAdapter, OllamaConfig
from agi_runpod import RunPodAdapter, RunPodConfig
from agi_tools import (
    Calculator,
    DocumentTextExtractor,
    EmbeddingUnavailableError,
    OllamaPassageEmbedder,
    ReadOnlyFileReader,
    ReadOnlyFileReaderConfig,
    TableCalculate,
    ReadOnlyFileSearch,
    WebSearch,
    WebSearchConfig,
    ReadOnlyFileSearchConfig,
    SearchRoot,
    ToolRegistry,
)

from .observe import ObservedModelAdapter, ObservedToolExecutor, RunObserver
from .runtime import OperatorResearchEngine
from .settings import ProjectSettings, load_profile


class SharedCaches:
    """One passage embedder and one document extractor, shared by engines built from it.

    The console builds an engine per reasoning tier; without this each would load its own
    copy of the embedding cache (tens of MB of vectors) into memory. Keyed by what decides
    their contents, so engines built from different settings never share by mistake.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._embedders: dict[tuple[object, ...], OllamaPassageEmbedder | None] = {}
        self._extractors: dict[Path, DocumentTextExtractor] = {}

    def embedder(self, settings: ProjectSettings) -> OllamaPassageEmbedder | None:
        key = (settings.retrieval.embedding_model, settings.ollama.base_url, settings.runtime_root)
        with self._lock:
            if key not in self._embedders:
                self._embedders[key] = _embedder(settings)
            return self._embedders[key]

    def extractor(self, settings: ProjectSettings) -> DocumentTextExtractor:
        cache_dir = settings.runtime_root / "cache" / "documents"
        with self._lock:
            if cache_dir not in self._extractors:
                self._extractors[cache_dir] = DocumentTextExtractor(cache_dir=cache_dir)
            return self._extractors[cache_dir]


def build_engine(
    settings: ProjectSettings,
    *,
    observer: RunObserver | None = None,
    library: tuple[LibrarySource, ...] = (),
    shared: SharedCaches | None = None,
) -> OperatorResearchEngine:
    """Bind the one-model, two-tool first slice without hidden fallbacks.

    An observer, when given, is told of each model and tool call as it happens (for a
    live display); it sees the calls but never changes them. ``library`` adds the folders
    the user approved in the console's Library (agi_knowledge) to the config's own.
    ``shared`` lets several engines (one per tier) use one embedder and extractor.
    """

    shared = shared or SharedCaches()

    routing_policy = get_routing_policy(settings.reasoning_tier)
    if settings.model_provider == "ollama":
        model_name = settings.ollama.model.strip()
        if not model_name:
            raise ValueError(
                "OLLAMA_MODEL must name an already-installed model; models are never pulled automatically"
            )
        adapter = OllamaAdapter(
            OllamaConfig(
                base_url=settings.ollama.base_url,
                allowed_models=(model_name,),
                timeout_seconds=settings.ollama.timeout_seconds,
                max_retries=settings.ollama.max_retries,
                max_tokens_per_request=settings.ollama.max_tokens,
                think=routing_policy.native_thinking,
                context_tokens=settings.ollama.context_tokens,
                keep_alive=settings.ollama.keep_alive,
            )
        )
    elif settings.model_provider == "runpod":
        model_name = settings.runpod.model.strip()
        if settings.runpod.api_key is None:
            raise ValueError("RUNPOD_API_KEY is required when MODEL_PROVIDER=runpod")
        adapter = RunPodAdapter(
            RunPodConfig(
                api_key=settings.runpod.api_key,
                endpoint_id=settings.runpod.endpoint_id,
                base_url=settings.runpod.base_url,
                model=model_name,
                timeout_seconds=settings.runpod.timeout_seconds,
                max_retries=settings.runpod.max_retries,
                max_tokens_per_request=settings.runpod.max_tokens,
            )
        )
    else:
        raise ValueError(f"Unsupported model provider: {settings.model_provider}")
    provider_settings = settings.ollama if settings.model_provider == "ollama" else settings.runpod
    profile = load_profile(settings.profile_path, settings.workspace_root).model_copy(update={"model": model_name})
    # The web needs both: the profile allowing web_search and the config switching it on.
    use_web = settings.web.enabled and WEB_SEARCH_TOOL in profile.allowed_tools
    if use_web and settings.web.api_key is None:
        raise ValueError(
            "web.enabled is true but BRAVE_SEARCH_API_KEY is not set; add it to the project's "
            ".env file or set web.enabled: false"
        )
    if not use_web and WEB_SEARCH_TOOL in profile.allowed_tools:
        profile = profile.model_copy(
            update={"allowed_tools": [name for name in profile.allowed_tools if name != WEB_SEARCH_TOOL]}
        )
    # Memory likewise: the profile allowing memory_recall and the config switching it on.
    use_memory = settings.memory.enabled and MEMORY_TOOL in profile.allowed_tools
    if not use_memory and MEMORY_TOOL in profile.allowed_tools:
        profile = profile.model_copy(
            update={"allowed_tools": [name for name in profile.allowed_tools if name != MEMORY_TOOL]}
        )
    configured_roots = tuple(str(path) for path in settings.document_roots)
    profile_roots = tuple(str(Path(path).resolve()) for path in profile.allowed_document_roots)
    if set(configured_roots) != set(profile_roots):
        raise ValueError("profile document roots must exactly match trusted project settings")

    registry = ToolRegistry()
    registry.register(Calculator())
    document_roots = tuple(
        SearchRoot(label=f"documents{index}", path=path)
        for index, path in enumerate(settings.document_roots, start=1)
    )
    # Library folders were checked when the user added them (agi_knowledge.check_folder);
    # one that has since gone missing is left out rather than failing the engine.
    added = tuple(source for source in library if source.folder.is_dir())
    document_roots += tuple(SearchRoot(label=source.label, path=source.folder) for source in added)
    if added:
        profile = profile.model_copy(
            update={
                "allowed_document_roots": [
                    *profile.allowed_document_roots,
                    *(str(source.folder) for source in added),
                ]
            }
        )
    configured = {f"documents{index}": path.name for index, path in enumerate(settings.document_roots, start=1)}
    names = configured | {source.label: source.name for source in added}
    folders = tuple(
        {
            "label": root.label,
            "name": names.get(root.label, root.label),
            "path": str(root.path),
            "origin": "config" if root.label in configured else "library",
        }
        for root in document_roots
    )
    # PDF and Word text is extracted once and cached by file hash, outside the workspace.
    extractor = shared.extractor(settings)
    embedder = shared.embedder(settings)
    search = ReadOnlyFileSearch(
        ReadOnlyFileSearchConfig(roots=document_roots),
        embedder=embedder,
        extractor=extractor,
    )
    try:
        # Embeds new or changed passages now (cached on disk), not inside a timed search.
        search.warm_up()
    except EmbeddingUnavailableError as exc:
        raise ValueError(
            f"retrieval.embedding_model {settings.retrieval.embedding_model!r} cannot be used ({exc}). "
            "Install it with `ollama pull <model>` or remove retrieval.embedding_model from the config."
        ) from exc
    registry.register(search)
    # What each folder holds for the search: files read, and files skipped with the reason.
    inventory = search.inventory()
    unreadable_files = tuple(item for entry in inventory.values() for item in entry["skipped"])
    reader = ReadOnlyFileReader(ReadOnlyFileReaderConfig(roots=document_roots), extractor=extractor)
    registry.register(reader)
    # Exact totals and counts over spreadsheet rows, through the reader's safety checks.
    registry.register(TableCalculate(reader))
    memory = None
    if use_memory:
        # Kept outside the workspace, beside the run logs.
        memory = FindingStore(settings.runtime_root / "memory" / "findings.sqlite3")
        registry.register(
            MemoryRecall(
                memory,
                MemoryRecallConfig(
                    roots={root.label: root.path for root in document_roots},
                    max_passages=settings.memory.max_passages,
                    max_web_age_days=settings.memory.max_web_age_days,
                ),
            )
        )
    if use_web:
        assert settings.web.api_key is not None
        registry.register(
            WebSearch(
                WebSearchConfig(
                    api_key=settings.web.api_key.get_secret_value(),
                    results_per_search=settings.web.results_per_search,
                    max_searches_per_day=settings.web.max_searches_per_day,
                    timeout_seconds=settings.web.timeout_seconds,
                    usage_path=settings.runtime_root / "cache" / "web_search_usage.json",
                )
            )
        )
    runtime = AgentRuntime(
        model_adapter=adapter if observer is None else ObservedModelAdapter(adapter, observer),
        tool_executor=registry if observer is None else ObservedToolExecutor(registry, observer),
        evaluator=RuleBasedEvaluator(),
        run_store=AtomicJsonRunStore(
            settings.runtime_root / "logs",
            forbidden_root=settings.workspace_root,
        ),
        enable_model_critique=routing_policy.allow_critique,
        routing_policy=settings.reasoning_tier,
        host_plan_search_questions=settings.planning.host_plan_search_questions,
        compose_calculations=settings.planning.compose_calculations,
        try_alternatives=settings.planning.try_alternatives,
        # The search's embedding model also checks that a figure fits the question.
        similarity=embedder.transient_similarities if embedder is not None else None,
        # Only Ollama's window is set by this config; RunPod's is the server's own.
        context_tokens=settings.ollama.context_tokens if settings.model_provider == "ollama" else None,
        # The configured values are the ones used: no step sends a larger reply limit
        # or a different temperature than the config names.
        temperature=provider_settings.temperature,
        max_output_tokens=provider_settings.max_tokens,
        tool_call_limits={WEB_SEARCH_TOOL: settings.web.max_searches_per_question, MEMORY_TOOL: 1},
    )
    run_host_precheck(
        policy=routing_policy,
        profile=profile,
        tools=registry.tools,
    )
    return OperatorResearchEngine(
        runtime=runtime,
        profile=profile,
        unreadable_files=unreadable_files,
        memory=memory,
        runtime_root=settings.runtime_root,
        folders=folders,
        inventory=inventory,
        reader=reader,
    )


WEB_SEARCH_TOOL = "web_search"
MEMORY_TOOL = "memory_recall"


def _embedder(settings: ProjectSettings) -> OllamaPassageEmbedder | None:
    model = (settings.retrieval.embedding_model or "").strip()
    if not model:
        return None
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
    return OllamaPassageEmbedder(
        base_url=settings.ollama.base_url,
        model=model,
        cache_path=settings.runtime_root / "cache" / f"embeddings-{safe_name}.json",
    )
