# Neural Nexus AI — Ultimate Hybrid NLP Engine

## Project Overview
Neural Nexus AI is an end-to-end enterprise NLP pipeline that bridges the gap between **Classical NLP (NLTK/Scikit-Learn)** and **Modern Deep Learning (Hugging Face Transformers)**. 
It leverages powerful deep learning models and API integrations to process, analyze, and translate text and voice inputs.

The system supports:
- **Speech-to-Text & Text-to-Speech** APIs for seamless voice interaction.
- **Emotion Detection** and **Keyword Extraction** (TF-IDF Lab).
- **Document Q&A (RAG)** using RoBERTa AI for context-aware question answering.
- **Web-based Gradio Interface** with breathtaking enterprise CSS for all NLP processing.

This helps developers and researchers demonstrate a comprehensive NLP workflow from raw text processing to advanced neural QA.

## Live Demo
<img src="Screenshot 2026-05-08 at 9.57.12 PM.png" alt="Neural Nexus AI Interface" width="800"/>

## Purpose
The purpose of this repository is to demonstrate how combining classical NLP techniques with modern deep learning models can automate language understanding, sentiment analysis, and context-based question answering within an intuitive and visually stunning enterprise application.

## Features
- **Multi-Feature Pipeline:** Voice note processing (STT), emotion detection, keyword extraction, and translation API.
- **Document Q&A (RAG):** Upload PDF documents or paste raw text to extract precise answers using RoBERTa.
- **Classical NLP Engine:** Tokenization, Lemmatization, Stopword Filtering, and TF-IDF Vectorization.
- **Lexical Semantics & Parsing:** POS Tagging, Named Entity Recognition (NER), and WordNet Semantic Analysis.
- **Deep Learning Models:** Transformer-based sequence classification (DistilBERT) and abstractive summarization (DistilBART).
- **Modern Web Interface:** A beautifully styled Gradio application (Dark mode, glassmorphism).

## Architecture
<img src="nlp_project_architecture.svg" alt="Architecture Diagram" width="800"/>

**Pipeline:**
- **Input Data** → Microphone audio, uploaded file, or raw text input.
- **Processing Engine** → 
  - STT via SpeechRecognition.
  - Deep Learning emotion analysis & Scikit-Learn TF-IDF.
  - Translation via Googletrans & TTS output via gTTS.
- **Q&A Retrieval** → PDF text extraction → RoBERTa-based Question Answering model.
- **Deployment:** 
  - Web App (Gradio Interface with custom CSS).

## Prerequisites
- Python 3.10+
- PyTorch & Transformers (Hugging Face)
- NLTK & Scikit-Learn
- Gradio & Streamlit
- SpeechRecognition, gTTS, googletrans

## Setup Instructions
1. **Clone & setup:**
```bash
git clone https://github.com/<your-username>/NeuralNexusAI.git
cd NeuralNexusAI
```

2. **Create a virtual environment:**
```bash
python -m venv .venv
source .venv/bin/activate   # Linux/Mac
.venv\Scripts\activate      # Windows
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## Project Structure
```text
NeuralNexusAI/
├── 01_Classical_NLP_Engine.ipynb     # Classical NLP analysis & TF-IDF
├── 02_Semantics_and_Parsing.ipynb    # Lexical semantics & parsing trees
├── 03_Deep_Learning_Models.ipynb     # Hugging Face transformers training/eval
├── app.py                            # Main Gradio application interface
├── core.py                           # Backend logic and API integrations
├── requirements.txt                  # Python dependencies
├── README.md                         # Project documentation
├── nlp_project_architecture.svg      # Architecture methodology diagram
└── Screenshots                       # Assorted UI screenshots
```

## Configuration
**1. Run Jupyter Notebooks**
For exploring classical NLP and deep learning models:
```bash
jupyter notebook
```

**2. Run Web App**
Start the Gradio enterprise server:
```bash
python app.py
```
Then open the displayed local URL (typically `http://127.0.0.1:7860`) in your browser.

## Results
- **Fast Text Analysis:** Real-time emotion detection and translation.
- **Accurate Q&A:** High-confidence answer extraction from complex PDF documents using RoBERTa.

## Contributing
Contributions are welcome! Please feel free to submit issues or pull requests.
