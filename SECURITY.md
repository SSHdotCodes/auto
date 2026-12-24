# Security

Auto is a probabilistic permission classifier. It can make false approvals and false denials, and cannot prove code safe. Keep native agent rules, human review for high-impact actions, and operating-system isolation appropriate to your workload.

The local daemon binds only loopback, uses a random per-run token, rejects browser origins, and avoids prompt logging. Model revisions and Transformers are pinned. Installers use isolated environments; loaders use absolute paths and do not interpolate tool arguments into shell commands. Missing context, invalid responses, timeouts, and model failures never silently approve a call.

This protects against accidental browser access and ordinary integration failures. It is not a boundary against malicious processes running as the same OS user, an administrator, a compromised coding agent, or another plugin that changes arguments after classification. Inputs from untrusted tools can attack the model itself; strong benchmark results are not a guarantee against prompt injection. Auto only checks actions that the host routes through its hooks.

Auto starts isolated from the project's files, but the agent's own project settings are out of its reach. In a folder you trust, a project's `.claude/settings.json` can switch off every Claude Code hook (`"disableAllHooks": true`) or set environment variables for them, and `claude -p` does not ask for trust. Read that file before you trust a project you did not write. To rule it out, put Auto's hook in Claude Code's [managed settings](https://code.claude.com/docs/en/settings), which projects cannot override. With `pip install --user`, Python also reads packages from the home folder named by `HOME`; an environment of its own does not.

Do not expose the local service, copy `runtime.json`, or attach credentials, private prompts, logs containing unrelated application data, or model-cache tokens to issues. `auto doctor` deliberately omits the bearer token. Auto's daemon log does not record requests, but review its contents before sharing it.

For a security vulnerability, use GitHub's **Report a vulnerability** feature on this repository. Share a minimal synthetic reproducer and the affected version. Use public issues for ordinary bugs without sensitive data. Current fixes target the latest release.
