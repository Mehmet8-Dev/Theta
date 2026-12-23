# Repository Guidelines

## Project structure

Rust binaries live in `apps/c2-server`, `apps/worker-daemon` and `apps/cli`. Keep shared worker logic in `crates/worker` and Android JNI bindings in `crates/mobile-ffi`. The React console lives in `apps/dashboard`, the Flutter app in `apps/mobile`. Version wire contracts under `proto/*/v1`. Keep deployment files in `infrastructure/` and record design decisions in `docs/adr/`.

## Development and testing

Run these commands from the repository root.

- `cargo build --workspace --locked` builds the host binaries and libraries.
- `cargo fmt --all --check` and `cargo clippy --workspace --all-targets --all-features --locked -- -D warnings` check Rust style and diagnostics.
- `cargo test --workspace --all-features --locked` runs unit and contract tests.
- `npm --prefix apps/dashboard ci && npm --prefix apps/dashboard run build` prepares the console.
- `tests/integration/c2-restart.sh` exercises disposable Docker services. Add `--web` for Chromium and worker recovery tests.
- `apps/mobile/build-arm64.sh` builds the debug APK. Run `flutter analyze` and `flutter test` inside `apps/mobile`.

Use rustfmt defaults, snake_case functions and PascalCase types. Name tests after observable behavior. Add a regression test for failure paths. Record physical device results separately from loopback tests.

## Graphify

Install `graphifyy[sql]==0.9.132` in an isolated Python environment. Use `graphify install --project --platform codex` for local Codex integration. Generate a local index with `graphify extract . --code-only`, then run `graphify cluster-only .` for the HTML report. Use `graphify def save_run` or `graphify query "worker registration"` for navigation. Verify incomplete Kotlin and Protobuf coverage against source. Keep generated graphs local.

## Contributions

Use scoped commit subjects such as `fix(c2): persist plans before dispatch`. Describe behavior changes, linked issues, test results and remaining hardware limitations in pull requests. Include screenshots for UI changes. Keep operator tokens, private keys, invitations and device measurements outside Git.
