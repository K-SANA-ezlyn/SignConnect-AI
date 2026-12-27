# SignConnect AI

An open-source project exploring Indian Sign Language (ISL) recognition and translation through computer vision and artificial intelligence.

## Project Overview

SignConnect AI aims to make communication more accessible by developing a web-based platform that can recognize Indian Sign Language gestures and convert them into text and speech.

The long-term vision includes:
- Real-time sign recognition through a webcam.
- Conversion of recognized signs into readable text.
- Natural-language sentence formation.
- Text-to-speech output.
- An accessible web interface.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Computer Vision | OpenCV |
| Landmark Detection | MediaPipe |
| AI Recognition | PyTorch (planned) |
| Backend API | FastAPI (planned) |
| Frontend | React + TypeScript (planned) |
| Local Language Model | Ollama (planned) |
| Speech Output | Text-to-Speech (planned) |

## Current Development Status

The project is currently in its dataset preparation and landmark extraction phase.

Completed:
- INCLUDE-50 dataset subset preparation.
- Dataset manifest and split organization.
- Video validation.
- MediaPipe Holistic landmark extraction.
- Sequence auditing and validation.
- Extraction of 1,666-dimensional landmark features per frame.

In progress:
- Sign recognition model development.
- Model evaluation.
- Backend and frontend development.
- Real-time webcam integration.
- Text and speech translation pipeline.

**Important:** Sign recognition and translation are not yet implemented as a complete working system. Recognition accuracy and real-world performance will need to be evaluated before the project can claim reliable ISL translation.

## Dataset

The project uses a selected subset of the INCLUDE-50 dataset.

The dataset is organized into:
- Training data
- Validation data
- Test data

Raw videos and processed landmark sequences are not included in this Git repository because of their size. Dataset users must obtain the source data separately and comply with its licensing and usage conditions.

## Project Structure

```text
SignConnect-AI/
├── ai_engine/
│   ├── camera/
│   ├── detection/
│   ├── preprocessing/
│   └── dataset preparation and validation scripts
├── dataset/
│   └── annotations/
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/K-SANA-ezlyn/SignConnect-AI.git
cd SignConnect-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Hardware Notes

Development and testing are currently being performed on a CPU-based Windows laptop. GPU acceleration is not required for the existing dataset preparation scripts.

## Project Goals

The goal is to build an open-source ISL recognition and translation website that can help bridge communication barriers between sign language users and non-signers.

Contributions, feedback, and suggestions are welcome as development progresses.

## License

A license has not yet been selected. Until one is added, do not assume that this repository grants permission to reuse or redistribute its contents.