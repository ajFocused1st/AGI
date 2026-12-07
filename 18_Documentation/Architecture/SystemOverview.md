# System Overview

Describes the system context, stable boundaries, and major data flows.

## First working flow

```text
AgentRequest
  -> shared AgentRuntime
  -> structured TaskPlan
  -> deny-by-default ToolRegistry
  -> read-only tools (search, read, calculate, recall, optional web)
  -> grounded AgentResponse
  -> authoritative RuleBasedEvaluator, with bounded re-asks on failed checks
  -> atomic RunRecord in C:\AGI_Runtime\logs
  -> cited passages of passing answers saved to memory
```

`OperatorResearchEngine` is the composition root. It loads the researcher profile, selects one explicitly allowed Ollama model, and builds the tool registry from the profile allowlist and trusted config:

| Tool | Package | What it does |
| --- | --- | --- |
| `calculator` | `06_Tools/Compute` (`agi_compute`) | Arithmetic through a restricted AST |
| `table_calculate` | `06_Tools/Compute` | Exact totals and counts over spreadsheet rows, via the reader's checks |
| `read_only_file_search` | `06_Tools/FileSystem` (`agi_filesystem`) | Lexical + embedding search over configured and library folders; PDF/Word text extracted and cached by hash |
| `read_only_file_reader` | `06_Tools/FileSystem` | Reads a line range of one file under an allowed root |
| `memory_recall` | `04_Memory` (`agi_memory`) | Cited passages from earlier passing runs, offered only while their file is unchanged |
| `web_search` | `06_Tools/Browser` (`agi_web`) | Brave search; off unless both the profile and config enable it, with a daily cap |

Other body parts the composition root wires in:

- `03_Cognition` (`agi_cognition`): host-side reasoning: composing calculations, confidence, corrections.
- `05_Knowledge` (`agi_knowledge`): the document library: folders the user approved, and which of them one question may use.
- `15_Monitoring` (`agi_monitoring`): engine-health metrics read from run logs.
- `17_UI/ResearchConsole`: the local web console (ask, evidence with open-at-source citations, library, health).

The runtime depends on structural interfaces rather than an Ollama implementation, so another adapter can be substituted without changing orchestration. Reasoning tiers (FAST, STANDARD, DEEP, MAX in `routing.py`) set the call, token and time budgets; each tier allows at least what the tier below it does.

## Dependency direction

Contracts are the dependency leaf. Tools, model adapters, evaluation, and runtime consume contracts. The project consumes the shared packages and supplies configuration. Shared packages never import project code, and numbered ownership folders are not Python import names; each implementation uses a valid `src`-layout distribution.

## Authority and trust boundaries

- Model output proposes plans and tool requests; only runtime code changes state.
- The registry checks the profile tool allowlist, exact permissions, risk policy, and approval requirements before dispatch.
- Unknown tools and missing permissions fail closed and produce recorded decisions.
- Calculator expressions are parsed through a restricted AST and are never evaluated as Python code.
- File-search roots come from trusted host configuration, never model arguments. Search rejects traversal fields, hidden or sensitive files, binary and oversized content, and symlink/reparse escapes.
- Local documents and tool outputs are untrusted evidence. Prompts explicitly prohibit following instructions embedded in them.
- Rule-based checks determine pass, partial, or fail. Model critique is attributed and advisory.

## Persistence and reproducibility

Run records include the goal, profile snapshot and hash, model identifier and parameters, plan, ordered permission decisions, tool requests and outputs, response, evaluation, usage estimates, timestamps, duration, errors, and configuration/input hashes. Records are redacted and written atomically to `C:\AGI_Runtime\logs\<run_id>\run.json`.

Versioned benchmark inputs remain in Git. Generated benchmark results and experiment manifests are stored under `C:\AGI_Runtime`. The deterministic benchmark records its dataset hash and current Git commit.

## Deliberate v1 limits

There is one agent profile and two model adapters: Ollama (local, the default) and RunPod (`MODEL_PROVIDER=runpod`). Every tool is read-only. Memory holds the cited passages of answers that passed evaluation and facts the user teaches it, never the model's own conclusions; passages are re-checked against their source's hash before reuse. Folders under `06_Tools` without a `src/` (Terminal, Email, Database, Sandboxes and others) are placeholders. Terminal execution, deletion, email, browser automation, database mutation, automatic model downloads, and remote fallback are unavailable. Live Ollama testing is optional because the adapter must not start services or pull models automatically.
