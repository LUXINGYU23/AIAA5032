# Persistent Pi worker

Pinned Pi 0.87.1 / Gondolin 0.12.0 sidecar on Node 24+, installed through `pnpm-lock.yaml`.
From the repository root: `pnpm --dir harnesses/pi install --frozen-lockfile`, then
`pnpm --dir harnesses/pi test`. Build the worker container from the repository root:
`docker build -f harnesses/pi/Dockerfile -t research-pi:0.1 .`.

Python owns run admission, evaluation budgets, domain validation and receipt publication.
The sidecar owns native Pi sessions, provider transport, tools and terminal submission.
Each research-agent instance has a separate process, workspace and artifact root. Credentials enter through
bootstrap JSONL, not command arguments or the guest environment.

The protocol binds campaign/scope/worker/epochs, profile/resource digests and attempt identity.
Committed attempts return their verified receipts; unsettled attempts require explicit
reconciliation. `recover-stopped.ts` seals evidence after the writer exits, then Python
reconciles that receipt and can issue a fresh bounded attempt. Existing accepted research batches
are retained. Candidate validation is a request/response exchange, with bounded repair.

Gondolin is the default isolation backend, with digest-bound task images and per-session
writable overlays. `RESEARCH_ISOLATION=macos` explicitly selects the local Seatbelt backend:
read/write path confinement, read-only task resources, stripped child environment, shell
network denial and timeout cleanup. It is not a VM and records `native:macos` in its snapshot.
Unsupported platforms fail rather than silently using an unrestricted shell.

Task VM recipes live under `tasks/{coloring,sequence,training}/resources/harness/image`.
Build and smoke each with `dist/build-task-guest.js` / `dist/smoke-task-guest.js`, passing
`--task <kind> --cache-dir .cache/harness`. Host dependencies: Docker, QEMU, cpio, lz4,
e2fsprogs and the Gondolin kernel/helpers. Guest memory is 4 GiB. Model evaluation uses
separate host/container resources; researcher guests never receive the oracle or holdout.

See `docs/architecture.md` and `docs/tasks.md` for project-level contracts and commands.

The v2 protocol exposes only the research loop. `tool-budget.ts` reserves and persists tool calls; `network.ts` enforces guest access rules. Basic tools are read/write/bash; guided tasks add inspection, validation, measured history and submission. The comprehensive sequence profile also binds its scientific context/compiler/query tools. No role-authoring or cross-worker inspection services are included. Builds delete dist before compilation so removed entrypoints cannot survive in generated output.
