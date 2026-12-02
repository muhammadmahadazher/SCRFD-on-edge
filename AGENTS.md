# Agent & Contribution Policy

All contributors and autonomous agents working on `SCRFD-on-edge` must follow this workflow:

1. **Branching & Pull Requests**
   - Never commit or push directly to `main`.
   - Always branch from the latest `origin/main` (e.g., `feat/<topic>`, `fix/<topic>`).
   - Open a **draft PR** as soon as the first useful commit is pushed to the feature branch.
   - Use the PR description and comments for handoff notes, exact commands run, test evidence, and review.

2. **Required Verification**
   - Run the CPU-only test suite locally before pushing.
   - Ensure GitHub Actions CI passes on the **latest head commit** of the PR (`gh pr checks --watch`).
   - Any hardware-dependent change (RKNN runtime, NPU model execution, board scripts) also requires recorded on-board test results on the **Orange Pi 5 Pro (RK3588S)** posted to the PR.

3. **Merging & Protections**
   - Merge only through GitHub after all CI checks pass on the latest PR commit, any required review is complete, and required hardware tests pass.
   - If a required test or conversion step is blocked, **keep the PR open** and document the exact blocker and reproducible workaround on the PR.
   - Never force-push `main`, never merge with failing/missing required checks, and never bypass branch protections.

4. **Repository Hygiene & Security**
   - Do **not** commit pretrained weights, compiled models (`*.onnx`, `*.rknn`), runtime shared libraries (`*.so`), private photos, credentials/tokens, stream URLs with passwords, or local virtual environments (`.venv/`).
   - Keep Phase 0 / board runtime environments intact; use separate environments for conversion tooling.
   - Report MobileNetV2 smoke-test timings separately from SCRFD detector timings.
