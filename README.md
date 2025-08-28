# AI Meeting Summarizer

AI Meeting Summarizer is a Python-based tool designed to automatically transcribe, analyze, and summarize meeting audio files using state-of-the-art machine learning models. It helps teams and individuals quickly extract actionable insights and concise summaries from lengthy meetings.

## Features

- **Automatic Speech Recognition (ASR):** Converts meeting audio to text.
- **Summarization:** Generates concise summaries of meeting transcripts.
- **Speaker Diarization:** Identifies and separates speakers in the audio (if supported).
- **Keyword Extraction:** Highlights key topics and action items.
- **Support for Multiple Audio Formats:** Works with `.wav`, `.mp3`, and more.
- **Model Integration:** Easily integrates with local or cloud-based ML models (e.g., Llama, Hugging Face Transformers).

## Requirements

- Python 3.8+
- pip (Python package manager)
- (Optional) CUDA-enabled GPU for faster inference

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/AI_Meeting_Summarizer.git
   cd AI_Meeting_Summarizer
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download or place your ML models:**
   - Place your model files (e.g., `llama-2-7b-chat.Q4_K_M.gguf`) in the `model/` directory.
   - Ensure large model files and test data are not tracked by git (see `.gitignore`).

## Usage

1. **Prepare your audio files:**
   - Place meeting audio files in a designated folder (e.g., `input/`).

2. **Run the summarizer:**
   ```bash
   python main.py --input input/meeting1.wav --output output/summary1.txt
   ```

   - Replace `main.py` and arguments as per your actual entry point and options.

3. **View the summary:**
   - The summary will be saved in the specified output file.

## Configuration

- Edit configuration files or command-line arguments to adjust model paths, summarization length, language, and other options.

## Directory Structure

```
AI_Meeting_Summarizer/
├── model/                # ML model files (not tracked by git)
├── testdata/             # Test data (not tracked by git)
├── input/                # Input audio files
├── output/               # Output summaries and results
├── main.py               # Main entry point
├── requirements.txt      # Python dependencies
├── .gitignore
└── README.md
```

## Notes

- **Large Files:** Model files, test data, and outputs are excluded from version control via `.gitignore`.
- **Customization:** You can integrate different ASR or summarization models by modifying the relevant code sections.
- **Privacy:** Ensure you comply with privacy regulations when processing meeting data.

## Contributing

Pull requests and suggestions are welcome! Please open an issue to discuss your ideas or report bugs.

## License

[MIT License](LICENSE) (or specify your license here)

## Acknowledgments

- [Llama](https://github.com/facebookresearch/llama)
- [Hugging Face Transformers](https://huggingface.co/transformers/)
- Open-source contributors and the Python community

