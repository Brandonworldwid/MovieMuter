# Security Policy

## Supported Versions

Only the latest release on `main` receives security and bug fixes.

| Version | Supported |
| :--- | :---: |
| `4.0.x` | Yes |
| `< 4.0.0` | No |

## Privacy & Local-First Design

- **All AI processing runs locally.** Audio extraction, Whisper transcription, HTDemucs vocal separation, and FFmpeg remuxing never upload media or audio to external servers.
- **No telemetry or analytics.** MovieMuter Pro does not collect usage telemetry.
- **Optional outbound requests** occur only when:
  - Downloading AI models from Hugging Face Hub or PyTorch/Demucs wheels during opt-in installation,
  - Checking for new releases via the GitHub Releases API,
  - Searching movie/TV metadata in Smart Renamer, or
  - Triggering user-configured Plex/Jellyfin refreshes or Discord webhooks.
- **Credentials & tokens** (Plex token, Jellyfin API key, Discord webhook) are stored locally in `%LOCALAPPDATA%\MovieMuter\settings.json` and are never logged or transmitted to third parties.

## Reporting a Vulnerability

If you discover a security vulnerability (such as unsafe archive extraction, command injection, path traversal, or credential leakage):

1. **Please do NOT open a public GitHub issue** with exploit details.
2. Report it privately using **GitHub Security Advisories** (*Security* tab → *Report a vulnerability*).
3. Include a clear description, reproduction steps, and affected version.

We aim to acknowledge reports within 72 hours and ship a fix as quickly as possible.
