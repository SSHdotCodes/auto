# Changelog

## Unreleased

**Run `auto install` again after upgrading.** The first and last fixes below change what is written to your agents'
settings, and a running daemon must restart (`auto install` does it for you).

Safety fixes for cases where Auto could be skipped, or approve a call without seeing everything it should have:

- **A project can no longer switch Auto off.** Agents start Auto inside the project, and Python looked there first, so
  a project with its own `json.py` ran that file instead of the check, and the call went ahead. Auto now starts
  isolated from the current folder in every agent, for its background server and in the installers, and hooks ignore
  `AUTO_MODEL_DIR`. A project you trust can still switch hooks off in its own Claude Code settings: see SECURITY.md.
- **Your latest message is never cut.** Long sessions were trimmed by paragraph, so only the last paragraph of your
  latest message was guaranteed, and one long paste dropped everything before it, including instructions such as
  "never touch production". Auto now trims by whole messages, keeps short ones before long ones, and returns review
  if your latest message does not fit. The first message and the newest action can be shortened, but no longer vanish.
- **Claude Code subagents are judged on what they did.** Their calls were scored without the subagent's own actions
  and results. Auto now reads the subagent's transcript, and those of the subagents that started it, or returns
  review if it cannot.
- **Claude Code's newest result is always included.** Claude Code writes its transcript about 0.1 seconds late, so the
  result just before a call could be missing. Auto now waits for the call to appear, or returns review.
- **Messages you send while Claude Code works count.** They were left out until now, including "stop, not that one".
- **Every result of parallel calls counts.** When Claude Code made several calls at once, Auto saw one of the results.
- **A slow start is a review.** Loading the model and scoring could outlast the hook's 180-second timeout, after which
  Claude Code and Copilot CLI let the call continue. Auto now answers review after 170 seconds, and Claude Code
  2.1.295 or later also blocks the call if the hook fails.
- `user_request` accepts a list of messages as well as text, and `trimmed` reports `user_messages` and
  `shortened_user_messages` instead of `user_paragraphs`.

## 0.4.0

- **More agents, one command.** `auto install` with no name connects every supported agent found on the computer,
  and the shell/PowerShell installers do the same by default. New hook integrations:
  - Claude Code (`PreToolUse` in `settings.json`);
  - Codex CLI (`hooks.json`);
  - Gemini CLI (`BeforeTool`, with prompt and result recording);
  - Cursor (`preToolUse`, `failClosed`);
  - GitHub Copilot CLI (`~/.copilot/hooks/auto.json`).

  They all run through a new `auto hook AGENT` command, so no PyTorch is loaded in the agent's process.
- **v3 models.** [auto-0.4b-3](https://huggingface.co/ProCreations/auto-0.4b-3) is the new default, with
  [auto-150m-3](https://huggingface.co/ProCreations/auto-150m-3) (successor to auto-200m-2) and
  [auto-3b-3](https://huggingface.co/ProCreations/auto-3b-3) for GPUs. On the new v3 benchmark (2,948 held-out tool
  calls in near-twin pairs) they score 93.1%, 88.8% and 96.0%, up from 70.2%, 69.9% and 72.1% for v2. Existing installations
  keep their configured model; switch with `auto configure --model auto-0.4b-3` and `auto download`.
- **auto-3b-3 support.** The runtime also runs decoder classifiers (SmolLM3): BF16, fused causal attention, the
  last-token head and the same context fitting. `AUTO_MODEL_DIR` loads a local model folder for development.
- **Frameworks:** `auto_gate.integrations` adds `check()` for custom harnesses, `claude_agent_hook` for the Claude
  Agent SDK, and `AutoMiddleware()` for LangChain v1 agents.
- **Long sessions are fitted instead of refused.** Over-budget requests keep:
  - the call;
  - the first and latest user messages;
  - the newest actions;
  - older user messages;
  - older actions that share rare identifiers with the call.

  Responses report `trimmed`. On long v3 benchmark items fitted to 8k tokens, auto-0.4b-3 keeps 91.8% accuracy
  (92.5% with full context; 85.5% when only the newest actions are kept). The fit size is 32,768 tokens on CUDA/ROCm
  and 8,192 on MPS/CPU, so a hook stays fast before every tool call. Set it with `auto configure --fit-tokens`; turn
  fitting off with `auto configure --fit-context off`.
- Hook installs edit only Auto's own entries and back up settings files first; uninstall leaves other hooks intact.
  A hook registered in Claude Code settings stays silent when Cursor or Copilot CLI run it with their own payloads.

## 0.3.0

- Add the pinned auto-200m-2-int4 (77 MB) and auto-200m-2-int8 (150 MB) checkpoints to the CLI, shell,
  PowerShell and Python installers. Existing settings and the default model are preserved.
- Load packed auto-quant-v1 safetensors directly with local, reviewed code. No remote Python, full floating-point
  model initialization, or full-model dequantization cache. Weight reconstruction matches the published format.
- Keep exact bounded-memory attention on CPU, MPS, CUDA and ROCm. Chunk embedding lookups, reuse expanded MLP
  weights only within the current layer, and preallocate MLP outputs instead of retaining chunks plus a copy.
  Temporary weights are released even on failure; embedding compute dtype follows CPU fallback.
- Reinstallation and explicit model downloads unload an old daemon so the next request uses the selected weights. Failed downloads preserve the previous model choice.
- Report the active quantization in runtime diagnostics. Add packed-format validation, independent dense-reference
  equivalence tests, forced-math allocation-growth tests, and real int4/int8 inference to all CPU CI platforms.
- Publish reproducible [v0.3.0 speed, memory and accuracy measurements](docs/verification/v0.3.0/README.md).

## 0.2.0

- **auto-200m-2**, a 149.6M-parameter ModernBERT-base model with the same 65,536-token context (96.33% on the
  3,000-item benchmark vs 96.77% for the pinned auto-0.4b-2), selectable with `--model auto-200m-2` in the CLI and
  all installers. It takes about half as long on CPU and needs about 1 GB of RAM once loaded instead of 1.9 GB.
  auto-0.4b-2 stays the default.
- **Long contexts no longer blow up memory where FlashAttention is unavailable.** Global layers use PyTorch's fused
  attention (or bounded query blocks where no fused kernel exists), sliding-window layers attend each block only to
  its window, and the per-token MLP runs in sequence chunks. No N×N score matrix or mask is allocated on CPU, Apple
  MPS, CUDA without FlashAttention, or ROCm. On an M4 Max, a 65,536-token auto-0.4b-2 request now needs +3.1 GB
  on MPS instead of +12.4 GB and takes 42 s instead of 366 s; on CPU, +2.9 GB and 142 s instead of +4.7 GB and
  810 s. On an RTX PRO 6000 it needs +1.8 GB; with every fused attention kernel disabled, at most +3.8 GB. The full
  benchmark through this path on CUDA came within one item of the published FlashAttention results for both
  models. Short requests are unchanged in output and slightly faster.
- Default context budget raised from 8,192 to 32,768 tokens; v0.1.0 settings that still had the old 8,192 default
  move to the new one, other saved budgets are kept.
- Optional FlashAttention works again on current installs: `kernels` pinned to 0.16.x (the range Transformers
  5.16.1 accepts); `auto download` stores the pinned kernel in Auto's data directory, also when
  `HF_HUB_DISABLE_TELEMETRY` is set, and the runtime loads that copy offline (kernels 0.16 cannot load a cached hub
  kernel offline by itself). If the kernel is missing or fails to load, Auto now uses its portable attention on the
  same GPU instead of falling back to CPU, and `auto doctor` reports why.
- Startup runs a tiny warm-up pass so GPU and kernel failures are caught before the first request.
- v0.1.0 configuration files load unchanged.

## 0.1.0

- Initial local runtime with pinned Auto-0.4b-2 weights and no inference network requirement.
- Pi, OpenCode, and Hermes integrations preserving user context and native permission boundaries.
- Isolated shell, PowerShell, and Python installers with automatic or explicit CPU/GPU builds.
- Portable exact attention for CPU, Apple MPS, NVIDIA CUDA, and supported AMD ROCm environments.
- Cross-platform CI, real-model smoke checks, and a responsive website with sourced evaluation charts.
