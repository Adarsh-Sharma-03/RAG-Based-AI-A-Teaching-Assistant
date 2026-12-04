# 🎓 RAG-Based AI – A Teaching Assistant

An AI-powered teaching assistant that helps students learn more effectively by answering questions directly from course videos. Instead of manually searching through hours of recorded lectures, users can simply ask questions in natural language and receive context-aware answers along with relevant video timestamps.

This project uses **Retrieval-Augmented Generation (RAG)** to understand course content, retrieve relevant information, and generate meaningful answers using locally running AI models.

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [How It Works](#-how-it-works)
- [Project Architecture](#-project-architecture)
- [Technology Stack](#-technology-stack)
- [Project Structure](#-project-structure)
- [Prerequisites](#-prerequisites)
- [Installation and Setup](#-installation-and-setup)
- [Downloading Required AI Models](#-downloading-required-ai-models)
- [Running the Project](#-running-the-project)
- [How to Use](#-how-to-use)
- [Generated Files](#-generated-files)
- [Troubleshooting](#-troubleshooting)
- [Limitations](#-limitations)
- [Future Improvements](#-future-improvements)
- [Acknowledgements](#-acknowledgements)

---

## 🚀 Overview

Traditional online learning often requires students to search through lengthy recorded lectures to find specific explanations or concepts.

This project addresses that problem by building an AI-powered teaching assistant that can understand the content of educational videos and answer questions based on the information discussed in those videos.

The system processes course videos, extracts their audio, converts speech into text, generates embeddings, and stores the processed information for semantic retrieval.

When a student asks a question, the system identifies the most relevant content and uses a Large Language Model (LLM) to generate an answer based on the retrieved context.

The goal is to make recorded educational content more searchable, interactive, and accessible.

## ✨ Key Features

- **Video-to-Audio Conversion:** Extracts audio from course videos using FFmpeg.
- **Speech Recognition:** Uses OpenAI Whisper Large-v2 to transcribe audio into text.
- **Timestamp Extraction:** Preserves timestamps associated with transcribed content.
- **Text Processing:** Organizes transcribed content into manageable text chunks.
- **Semantic Embeddings:** Uses BGE-M3 to convert text chunks into numerical vector representations.
- **Semantic Search:** Uses cosine similarity to identify relevant content based on user queries.
- **Context-Aware Responses:** Uses DeepSeek-R1 (1.5B) to generate answers from retrieved course material.
- **Video Reference:** Provides relevant video information and timestamps to help students locate the original explanation.

## ⚙️ How It Works

The project follows a Retrieval-Augmented Generation (RAG) pipeline consisting of two major stages.

### 1. Data Processing and Knowledge Preparation

**Step 1: Video to Audio Conversion**

Course videos are processed using FFmpeg to extract their audio into MP3 files.

**Step 2: Audio Transcription**

OpenAI Whisper Large-v2 processes the extracted audio and converts speech into text while preserving timestamp information.

**Step 3: JSON Generation**

The transcribed information is organized into structured JSON files containing relevant video and text information.

**Step 4: Text Chunking**

The transcribed content is divided into smaller text chunks to make semantic retrieval more effective.

**Step 5: Embedding Generation**

BGE-M3 converts the text chunks into high-dimensional numerical vectors using the Ollama API.

**Step 6: Embedding Storage**

The generated embeddings and associated metadata are stored locally using Joblib for subsequent retrieval.

### 2. Question Answering and Retrieval

**Step 1: User Query**

The student enters a question about the course content.

**Step 2: Query Embedding**

The question is converted into a numerical vector using the same BGE-M3 embedding model.

**Step 3: Similarity Search**

Cosine similarity is calculated between the query embedding and the stored course-content embeddings.

**Step 4: Context Retrieval**

The most relevant text chunks are retrieved and their associated metadata is collected.

**Step 5: Answer Generation**

The retrieved information is provided as context to DeepSeek-R1 (1.5B), which generates a contextual answer.

**Step 6: Video Reference**

The relevant video information and timestamps help students navigate to the original course explanation.

## 🏗️ Project Architecture

```text
                 COURSE VIDEOS
                       |
                       v
                FFmpeg Processing
                       |
                       v
                 Audio Files
                       |
                       v
              Whisper Large-v2
              (Speech-to-Text)
                       |
                       v
                Transcription
                       |
                       v
                 JSON Files
                       |
                       v
                  Text Chunks
                       |
                       v
                    BGE-M3
                 (Embeddings)
                       |
                       v
              Embedding Storage
                  (Joblib)
                       |
                       |
              -------------------
                       |
                       v
                  USER QUERY
                       |
                       v
              BGE-M3 Embedding
                       |
                       v
               Cosine Similarity
                       |
                       v
               Relevant Chunks
                       |
                       v
              DeepSeek-R1 (1.5B)
                       |
                       v
                AI-GENERATED
                    ANSWER
                       |
                       v
             Relevant Video Reference
```

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| FFmpeg | Extracting audio from video files |
| OpenAI Whisper Large-v2 | Speech recognition and translation |
| JSON | Structured transcription storage |
| BGE-M3 | Text and query embeddings |
| Ollama | Local AI model execution and embedding API |
| DeepSeek-R1 (1.5B) | Contextual answer generation |
| NumPy | Numerical computations |
| Pandas | Data processing |
| Scikit-learn | Cosine similarity calculation |
| Joblib | Local embedding and metadata storage |

## 📁 Project Structure

```text
RAG-Based-AI-A-Teaching-Assistant/
│
├── jsons/
│   └── Transcription JSON files
│
├── video_to_mp3.py
│   └── Extracts audio from course videos
│
├── mp3_to_json.py
│   └── Converts audio into timestamped text
│
├── stt.py
│   └── Speech-to-text processing
│
├── preprocessed_jsons.py
│   └── Generates embeddings from JSON data
│
├── preprocessed jsons copy.py
│   └── Alternative/batch embedding processing
│
├── process_incoming.py
│   └── Processes user queries and generates answers
│
├── README.md
│   └── Project documentation
│
└── Additional generated files
    └── Embeddings and metadata (created locally)
```

*Note: Generated embedding files and downloaded model weights are not included in this GitHub repository.*

## 💻 Prerequisites

Before running the project, make sure you have the following installed:

1. **Python 3.10 or compatible version**
2. **FFmpeg**
3. **Ollama**
4. **Git**
5. Sufficient disk space and RAM for the AI models.

### Hardware Recommendations

- A modern multi-core CPU.
- At least 16 GB RAM is recommended for a more comfortable local workflow.
- A compatible GPU with sufficient VRAM can significantly improve model inference speed.
- Additional disk space is required for Whisper and Ollama model downloads.

Whisper Large-v2 is a relatively large model, so processing speed and memory requirements depend on your hardware.

## 📥 Installation and Setup

### Step 1: Clone the Repository

Open your terminal and execute:

```bash
git clone https://github.com/Adarsh-Sharma-03/RAG-Based-AI-A-Teaching-Assistant.git
```

Navigate to the project directory:

```bash
cd RAG-Based-AI-A-Teaching-Assistant
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

### Step 3: Install Python Dependencies

Install the required packages:

```bash
pip install openai-whisper
pip install numpy pandas scikit-learn joblib requests
```

Install any additional dependencies required by the individual scripts if necessary.

### Step 4: Install FFmpeg

FFmpeg is required for extracting audio from video files and is an external system dependency.

**Windows:**

Using Chocolatey:

```bash
choco install ffmpeg
```

Or using Scoop:

```bash
scoop install ffmpeg
```

**Ubuntu/Debian:**

```bash
sudo apt update
sudo apt install ffmpeg
```

**macOS:**

```bash
brew install ffmpeg
```

Verify the installation:

```bash
ffmpeg -version
```

## 🤖 Downloading Required AI Models

**Important:** The AI model weights are not included in this GitHub repository. You must download them separately before running the project.

### 1. OpenAI Whisper Large-v2

Install the Whisper Python package:

```bash
pip install openai-whisper
```

The project loads the model using:

```python
import whisper

model = whisper.load_model("large-v2")
```

Whisper automatically downloads the required model weights when they are first loaded, if they are not already available locally.

You do not need to manually upload Whisper model files to GitHub.

Official repository:

https://github.com/openai/whisper

### 2. Install Ollama

Download and install Ollama from:

https://ollama.com/download

After installation, verify it:

```bash
ollama --version
```

Make sure the Ollama service is running before executing the project.

### 3. Download BGE-M3 Embedding Model

Open your terminal and execute:

```bash
ollama pull bge-m3
```

This downloads the embedding model required for generating vector representations of course content and user queries.

Official model page:

https://ollama.com/library/bge-m3

### 4. Download DeepSeek-R1 (1.5B)

Execute:

```bash
ollama pull deepseek-r1:1.5b
```

This downloads the language model used for generating answers from retrieved context.

Official model page:

https://ollama.com/library/deepseek-r1

### 5. Verify Downloaded Models

Run:

```bash
ollama list
```

Make sure the following models are available:

```text
bge-m3
deepseek-r1:1.5b
```

Whisper Large-v2 is managed separately through its Python package.

## ▶️ Running the Project

Once all dependencies and models are installed, follow the processing sequence.

### Step 1: Prepare Course Videos

Place your course video files in the appropriate input directory.

Update the file paths inside the scripts according to your local directory structure.

### Step 2: Extract Audio

Execute:

```bash
python video_to_mp3.py
```

This extracts audio from the course videos using FFmpeg.

### Step 3: Generate Transcriptions

Execute:

```bash
python mp3_to_json.py
```

This processes the extracted audio using Whisper Large-v2 and generates structured JSON transcription files.

### Step 4: Generate Embeddings

Execute the appropriate embedding preprocessing script:

```bash
python preprocessed_jsons.py
```

Alternatively, use the batch-processing version if that matches your dataset and workflow:

```bash
python "preprocessed jsons copy.py"
```

The generated embeddings and metadata are stored locally for retrieval.

### Step 5: Start Asking Questions

Ensure Ollama is running and both BGE-M3 and DeepSeek-R1 are downloaded.

Execute:

```bash
python process_incoming.py
```

You can now submit questions related to the processed course material.

*Note: The scripts may require input/output directory configuration and compatible JSON data before execution. Follow the expected file paths and data structure in the source code.*

## 🧑‍🎓 How to Use

After preparing the course data and embeddings:

1. Start the query-processing script.
2. Enter a question related to the processed educational videos.
3. The system converts the question into an embedding.
4. Relevant content is retrieved using cosine similarity.
5. DeepSeek-R1 generates an answer using the retrieved context.
6. Use the returned video information and timestamps to locate the original explanation.

Example questions:

- What is Retrieval-Augmented Generation?
- Explain how embeddings work.
- What is the difference between supervised and unsupervised learning?
- Explain the concept discussed in the video about neural networks.

The answers depend on the content available in the processed course videos.

## 📦 Generated Files

The following files are generated locally during execution:

| Generated Data | Description |
|---|---|
| MP3 files | Extracted audio from videos |
| JSON files | Timestamped transcription data |
| Embedding files | Numerical vector representations |
| Metadata files | Associated text and video information |

These files are generated during processing and are not necessarily included in the repository.

## 🐛 Troubleshooting

**1. FFmpeg not found**

Make sure FFmpeg is installed and added to your system PATH.

Verify using:

```bash
ffmpeg -version
```

**2. Whisper model loading issues**

Ensure that the Python environment has PyTorch and OpenAI Whisper installed correctly.

```bash
pip install -U openai-whisper
```

Also ensure sufficient available memory and disk space for Large-v2.

**3. Ollama connection error**

Make sure Ollama is installed and its service is running.

Check available models:

```bash
ollama list
```

**4. Missing BGE-M3 model**

Execute:

```bash
ollama pull bge-m3
```

**5. Missing DeepSeek model**

Execute:

```bash
ollama pull deepseek-r1:1.5b
```

**6. JSON KeyError or missing data**

Check whether the JSON keys expected by the preprocessing scripts match the keys generated by the transcription script.

Also verify that the required JSON files exist in the expected directory.

## ⚠️ Limitations

- Processing long videos can take considerable time, especially on CPU-only systems.
- Whisper Large-v2 requires significant computational resources.
- Answer quality depends on transcription accuracy and retrieved context.
- The current implementation uses local embedding storage and cosine similarity rather than a dedicated vector database.
- The project requires locally installed AI models and a running Ollama service.
- The answer generation process is limited to the information available in the processed course material.

## 🔮 Future Improvements

- Develop an interactive web-based user interface.
- Integrate a dedicated vector database for scalable semantic retrieval.
- Implement improved chunking and retrieval strategies.
- Add support for multiple courses and video collections.
- Improve response accuracy through reranking and retrieval optimization.
- Add conversation history and follow-up question support.
- Provide clickable video timestamps for direct navigation.
- Optimize model inference for better performance.

## 🙏 Acknowledgements

This project uses several open-source technologies and AI models:

- [OpenAI Whisper](https://github.com/openai/whisper) – Speech recognition and translation.
- [FFmpeg](https://ffmpeg.org/) – Audio and video processing.
- [Ollama](https://ollama.com/) – Local AI model execution.
- [BGE-M3](https://ollama.com/library/bge-m3) – Text embedding generation.
- [DeepSeek-R1](https://ollama.com/library/deepseek-r1) – Language model for answer generation.
- [Scikit-learn](https://scikit-learn.org/) – Similarity calculations.

---

## 👨‍💻 Author

**Adarsh Sharma**

GitHub: [@Adarsh-Sharma-03](https://github.com/Adarsh-Sharma-03)

---

⭐ If you find this project useful, consider giving it a star on GitHub!
