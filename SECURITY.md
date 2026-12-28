# Security model

uai is a local app. It downloads only from the official domains below, over HTTPS, and it never
sends prompts or models anywhere else.

## Downloads and verification

| What | Source | Verification |
| --- | --- | --- |
| App code (`install.sh`, `install.ps1`) | `github.com/51bodila/all-uncensored-ai` (git clone/pull or the main-branch zip) | HTTPS + the official repository |
| Python (when missing) | `astral.sh/uv/install.sh` or `astral.sh/uv/install.ps1` | HTTPS only; Astral publishes no checksum for these installer scripts. The installer runs with `UV_NO_MODIFY_PATH` and reads no stdin. |
| Ollama | pinned GitHub release assets (`v0.40.21`) | SHA-256 checked against that release's `sha256sum.txt` before the script or setup runs |
| cloudflared (only `uai grokbot`) | pinned GitHub release (`2026.12.0`) | SHA-256 published in the release notes and checked before extraction or `chmod` |
| Models | `huggingface.co` GGUF repos, pulled by Ollama | HTTPS; Ollama verifies the files it downloads |

The uv installer script is the one download without an upstream checksum. If that is not acceptable
for your environment, install Python 3.9+ or uv yourself first; `install.sh` and `install.ps1` use an
existing interpreter or `uv` and never fetch the script in that case.

## Network exposure

- Ollama and the grokbot bridge listen on `127.0.0.1` only.
- The only public link is the Cloudflare quick tunnel started by `uai grokbot`, and every request to
  it needs the generated key.

## Reporting

Open an issue at https://github.com/51bodila/all-uncensored-ai/issues (or the fork you use) without
including secrets or personal data.
