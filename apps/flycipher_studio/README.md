# FlyCipher Studio

Apple-inspired desktop viewer for the existing FlyCipher V3 MB-2.0 engine.

## Install

From the FlyCipher project root:

```bash
cd ~/FlyStudy/FlyCipher/brain
source .venv/bin/activate
python -m pip install PySide6
```

## Install the app without changing existing scripts

Extract the supplied ZIP into the project root. The app folder should be:

```text
brain/
└── apps/
    └── flycipher_studio/
        ├── flycipher_studio.py
        └── README.md
```

Your existing `src/` and `data/` folders remain unchanged.

## Launch

```bash
python apps/flycipher_studio/flycipher_studio.py
```

The app imports the existing modules `src/flycipher_v3_mb.py` and
`src/flycipher_v3_mb20_associative.py`. It does not edit or overwrite them.

## What it displays

- Ciphertext, model prediction, and reference plaintext.
- Per-character green/red correctness highlighting.
- Amber highlighting for correct characters whose ciphertext symbol was unseen in support.
- Episode progress, episode history, per-method metrics, and a character inspector.
- KC associative memory, MBON associative memory, and direct lookup comparison.

## Evaluation isolation

The worker first generates predictions for the selected training episodes without
opening `query_labels.jsonl`. Only after the prediction phase finishes does it
load the labels and calculate correctness. The reference plaintext is therefore
not available to the model during prediction. The UI can show live ciphertext
and prediction previews while the reference pane remains locked.

## Notes

- Set Episode limit to a small number for a quick smoke test; `0` means all training episodes.
- This initial viewer processes episodes sequentially in a background Qt thread. The Workers control is displayed for future compatibility and is not used for parallel execution in this build.
- Results are kept in memory for the current app session; the app does not overwrite or create MB-2.0 result JSON files.
- Spaces, newlines, and tabs are made visible in comparison panes (`·`, `↵`, `⇥`).
- This is a Python desktop viewer, not a packaged signed macOS application.
