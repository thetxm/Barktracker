# BarkTracker: notes for Claude

A bark logger for a Raspberry Pi or a small PC (Intel N100): FastAPI + vanilla JS dashboard, sound-model
detection (YAMNet via TFLite, fmn04/06/10 via ONNX Runtime), per-dog identification, ordinance-based
complaint reports.

## This is a fork

- This repo is github.com/thetxm/Barktracker, a public fork of github.com/longblonde/Barktracker (`upstream`).
- Branch `model-choice` adds: choosing the sound model, a second model listening along, comparing models on
  clips and captures, and a low cut for the loudness gate. **Start with `docs/MODELS.md`**: how it works, which
  file does what, rules to keep, how to add a model, and the plan for the next step (learning from labels).
- `main` follows upstream. `model-files` is an unrelated branch that only holds the ONNX files
  `scripts/download_model.sh` fetches; if a file changes, update its SHA-256 in that script.
- Keep changes easy to offer upstream: defaults behave as before (YAMNet, low cut off), the dashboard and docs
  stay in English, and the Raspberry Pi 4 stays supported.
- Fork commits use the fork owner's own GitHub identity, not `longblonde`.
- Update from upstream: `git fetch upstream && git merge upstream/main` on `main`, then merge `main` into the branch.

## Devices

| | Raspberry Pi 4/5 | Intel N100 (or similar small PC) |
|---|---|---|
| System | 64-bit Raspberry Pi OS, systemd | 64-bit Debian/Ubuntu, directly or in a Proxmox VM/LXC, systemd |
| Suggested model | YAMNet or fmn04 (Pi 5: fmn06) | fmn06, YAMNet listening along |
| Architecture | aarch64 | x86_64 (AVX2, no AVX-512) |
| Watch out for | CPU time: one check at a time, 4 cores | Passing the microphone into the VM/LXC; no Pi temperature or power readings |

The fork owner runs it on an Intel N100 under Proxmox. Code must run on both architectures: no compiled
dependencies without wheels for both, and nothing that needs a GPU.

## Where things stand (upstream)

- `main` is v0.16.2 (v0.15.0 was the `refactor` branch; v0.16.0 `theme-liveband`; v0.16.1 sped up Dogs/dashboard on a long direction log; v0.16.2 Clips loads as you scroll; all 2026-10-30). `main` gets one squashed commit per
  release, titled `vX.Y.Z: ...`; work happens on a dev branch the owner tests on the Pi first (they
  call it "the test branch"). Don't merge to main unless asked.
- The owner's questions in `docs/REFACTOR-QUESTIONS.md` are all answered (#6, labelling a whole
  discovered group, done 2026-10-30).
- The Pi: Raspberry Pi 4 (4 GB), 64-bit Raspberry Pi OS, at 192.168.1.185, service `barktracker`
  (systemd), dashboard on port 8080, repo at `~/barktracker`. Microphone: Google AIY Voice HAT v1
  (two MEMS mics 7.1 cm apart, stereo at 48 kHz, `dtoverlay=googlevoicehat-soundcard`), direction on.
  The HAT has no hardware gain: set to boost +18 dB, ignore quieter than -62 dBFS (2026-10-30, measured
  with a clap test; see `docs/MICROPHONES.md`). Bark threshold is on trial at 0.15 (default 0.35).

## Layout

- `barktracker/` Python package. Key modules: `detector.py` (live detection), `models.py` (which sound models
  there are, comparing them), `classifier.py` (running them), `refine.py` (second pass over finished clips), `identify.py` (kNN dog matching, direction priors), `array.py` (direction from
  two mics, live wedge scans), `ordinance.py` (rules, quiet hours incl. weekends, reports), `alerts.py`
  (alert list: clip ends, still barking, daily/weekly summaries), `themes.py` (themes + picture packs),
  `advanced.py` (Settings > Advanced: module constants that can be overridden at runtime),
  `discover.py` (unnamed-dog groups, rhythm), `web.py` (all endpoints), `settings.py` (dashboard
  overrides of config.yaml), `backup.py` (USB backup/restore).
- `barktracker/static/`: `core.js` (helpers, router, live band), one file per page (`dashboard.js`,
  `clips.js`, `report.js`, `dogs.js`, `tuning.js`, `settings.js`), `models.js` (everything about sound models,
  used by three pages), `main.js` starts it. No build step.
- Settings saved from the dashboard live in the database (meta `app_settings`), not config.yaml.

## Working rules (from the upstream owner; in this fork the commit identity differs, see above)

- Run tests before committing: `find . -name __pycache__ -prune -exec rm -rf {} +; python3 -m pytest -q -p no:cacheprovider`
  (on the Pi use the venv: `.venv/bin/python -m pytest ...`).
- Commit as `longblonde <longblonde@users.noreply.github.com>`; end messages with
  `Co-Authored-By: Claude <noreply@anthropic.com>`.
- Never commit the owner's audio, recordings or database, and keep personal data (real names,
  addresses, emails) out of the repo, screenshots and commit messages. Demo data uses placeholders
  (123 Elm St, J. Smith, Jane Doe, City of Anytown).
- Don't break existing features while experimenting; keep the README in step with changes.
- On the Pi, restart after code changes: `sudo systemctl restart barktracker`; logs:
  `journalctl -u barktracker -f`. Careful with `pkill -f` patterns that match your own shell.
- Browser checks: the page is served with `Cache-Control: no-cache` and versioned script URLs, so a
  restart is enough; don't use `window.prompt` (embedded browsers ignore it).
