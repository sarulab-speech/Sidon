---
title: MT-Sidon Demo
emoji: 🎙️
colorFrom: purple
colorTo: green
sdk: gradio
sdk_version: "6.11.0"
python_version: "3.10.13"
app_file: app.py
pinned: false
license: cc-by-nc-4.0
models:
- sarulab-speech/MT-Sidon
---

Speech restoration and speaker-activity-guided extraction of one to four speakers with MT-Sidon.

Model: [sarulab-speech/MT-Sidon](https://huggingface.co/sarulab-speech/MT-Sidon).
Audio samples: [sarulab-speech/MT-Sidon-samples](https://huggingface.co/spaces/sarulab-speech/MT-Sidon-samples).
Code: [sarulab-speech/Sidon](https://github.com/sarulab-speech/Sidon).

Set the `MTSIDON_MODEL` variable to an MT-Sidon release (a Hub repository or a directory), and copy the repository's
`src/` directory next to `app.py`.
