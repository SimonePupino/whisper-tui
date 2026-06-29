# whisper-tui

A Textual-based Terminal User Interface (TUI) for OpenAI Whisper audio transcription.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![Textual](https://img.shields.io/badge/textual-TUI-purple.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## Overview

`whisper-tui` is a terminal-based interface that provides an interactive way to use OpenAI's Whisper speech recognition model. It allows you to transcribe audio files and capture 
terminal output all from within a sleek, keyboard-driven TUI.

## Features

- 🎙️ **Audio Transcription** — Transcribe audio files using OpenAI's Whisper model
- 🖥️ **Terminal UI** — Clean, modern interface built with [Textual](https://textual.textualize.io/)
- ⌨️ **Keyboard Driven** — Navigate and control the app with keyboard shortcuts
- 📂 **File Browser** — Browse and select audio files from within the TUI
- 📋 **Copy to Clipboard** — Easily copy transcription results
- 💾 **Export Results** — Save transcriptions to text files
- 🎨 **Themed** — Customizable color schemes and styling

## Requirements

- Python 3.8 or higher
- [Textual](https://textual.textualize.io/) (TUI framework)
- [openai-whisper](https://github.com/openai/whisper) (speech recognition)
- Additional dependencies listed in `requirements.txt`

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/simonepupino/whisper-tui.git
cd whisper-tui
```

### 2. Create a virtual environment (recommended)

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** Installing `openai-whisper` requires `ffmpeg` to be installed on your system.
> - **macOS:** `brew install ffmpeg`
> - **Ubuntu/Debian:** `sudo apt install ffmpeg`
> - **Windows:** Download from [ffmpeg.org](https://ffmpeg.org/download.html)

## Usage

Run the TUI with:

```bash
python tui.py
```

### Keybindings

| Key            | Action                       |
|----------------|------------------------------|
| `ctrl+x`       | Stop transcription           |
| `ctrl+r`       | Start transcription          |
| `ctrl+q`       | Quit the application         |
| `ctrl+p`       | Show help / keybindings      |

## Configuration

TBD

### Example environment variables

TBD

## Project Structure

```
whisper-tui/
├── whisper_tui.py     # Main application entry point
├── requirements.txt   # Python dependencies
├── README.md          # This file
└── LICENSE            # License file
```

## How It Works

1. Launch the TUI in your terminal.
2. Select an audio file (`.mp3`, `.wav`, `.m4a`, etc.) from samples folder.
3. Select a model for transcription, if not present it will be automatically downloaded
3. Press `ctrl+r` to start the transcription — Whisper will process the audio and stream results into the UI.
4. Collect the result from outputs folder.

## Troubleshooting

TBD

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, open an issue first to discuss what you'd like to change.

## License

This project is licensed under the MIT License

## Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper) — Speech recognition model
- [Textual](https://textual.textualize.io/) — TUI framework
- [Rich](https://rich.readthedocs.io/) — Terminal formatting
