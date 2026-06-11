# RAGDoc AI 🚀
> A State-of-the-Art OCR Extraction and Retrieval-Augmented Generation (RAG) Document Q&A Pipeline powered by Google Gemini and ChromaDB.

[![Python Version](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![Google Gemini](https://img.shields.io/badge/Gemini%20API-1.5%20Flash-orange.svg)](https://aistudio.google.com/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-App-red.svg)](https://streamlit.io/)
[![Vector Database](https://img.shields.io/badge/ChromaDB-Vector%20Store-blueviolet.svg)](https://www.trychroma.com/)

---

## 📖 Table of Contents
1. [Overview](#-overview)
2. [System Architecture](#-system-architecture)
3. [Key Features](#-key-features)
4. [Component Deep Dive](#-component-deep-dive)
5. [Installation & Setup](#-installation--setup)
6. [CLI Usage Guide](#-cli-usage-guide)
7. [Streamlit RAG App Guide](#-streamlit-rag-app-guide)
8. [Configuration Options](#-configuration-options)

---

## 🌟 Overview

**RAGDoc AI** is an enterprise-grade document intelligence platform that bridges the gap between raw document files (scanned images, invoices, multi-page PDFs) and interactive semantic Q&A. 

By combining **OpenCV-based image enhancement**, **text region detection**, and **Google's Gemini Vision API**, the system performs highly accurate text extraction. The extracted information is then parsed, structured into entities, chunked, and loaded into an in-memory **ChromaDB vector database** for semantic search, enabling users to chat directly with their documents in a clean Streamlit interface.

---

## 🏗️ System Architecture

RAGDoc AI operates as a clean, decoupled five-stage processing pipeline for OCR, feeding directly into a Retrieval-Augmented Generation (RAG) system.

### 1. Processing Pipeline Workflow

```mermaid
flowchart TD
    A[Scanned Document: PDF or Image] --> B[load_document]
    B -->|Convert PDF Pages to Image List| C[Image Preprocessor]
    
    subgraph Preprocessing [Image Enhancement]
        C --> C1[Grayscale Conversion]
        C1 --> C2[Bilateral/Gaussian Denoising]
        C2 --> C3[CLAHE Contrast Enhancement]
        C3 --> C4[Adaptive/Otsu Thresholding]
        C4 --> C5[Skew Angle Detection & Deskewing]
        C5 --> C6[Optimal Scale Resize]
    end
    
    C6 --> D[Text Detector]
    
    subgraph Detection [Region Localization]
        D --> D1[Contour Analysis Morphological]
        D --> D2[Optional EAST Scene Text Detector]
        D1 & D2 --> D3[Overlap Merging & Filtering]
    end
    
    D3 -->|Cropped Text Regions| E[Gemini OCR Handler]
    
    subgraph OCR [API Extraction & Orchestration]
        E --> E1[Parallel Workers ThreadPool]
        E1 --> E2[OCR Caching File-based]
        E2 --> E3[Rate-Limit Exponential Backoff]
        E3 --> E4[Gemini-1.5-Flash Vision API]
    end
    
    E4 -->|Raw Text Fragments| F[Post-Processor]
    
    subgraph Formatting [Text Structuring]
        F --> F1[Artifact & Noise Removal]
        F1 --> F2[Line/Paragraph Reconstruction]
        F2 --> F3[Spell Checker pyspellchecker]
        F3 --> F4[Regex Entity Extractor Date, Email, Phone, Currency]
    end
    
    F4 --> G[(Structured JSON & Text Output)]
```

### 2. RAG (Retrieval-Augmented Generation) Architecture

```mermaid
flowchart LR
    A[(Structured Output)] --> B[Document Chunking]
    B --> C[Gemini Embeddings API gemini-embedding-001]
    C --> D[(ChromaDB Vector Store)]
    
    E[User Query] --> F[Embed Query]
    F --> G[Vector Similarity Query Cosine]
    D -->|Retrieve top_k Chunks| G
    G --> H[Prompt Generation Context + Query]
    H --> I[Gemini Generative Model]
    I --> J[AI Response + Document Sources]
```

---

## ✨ Key Features

- **Document Processing**: Handles standard rasterized images (`.png`, `.jpg`, `.jpeg`, `.webp`) and multi-page documents (`.pdf`).
- **Advanced Preprocessing Engine**: Improves downstream OCR accuracy on noisy scans using bilateral filtering, Contrast Limited Adaptive Histogram Equalization (CLAHE), deskewing (up to ±45 degrees rotation), and Otsu binarization.
- **Intelligent Region Detection**: Identifies bounding boxes around text using mathematical contours or EAST neural networks to avoid feeding full high-resolution pages directly into API requests.
- **Production-Ready OCR Orchestration**:
  - **Caching**: Local file-system cache (`.cache/ocr/`) based on image hashes to prevent duplicate API requests and costs.
  - **Concurrence**: Parallel processing of multiple text regions using Python's `ThreadPoolExecutor`.
  - **Robustness**: Automatic rate-limiting detection and retry with exponential backoff on API resource exhaustion errors.
- **Entity & Information Extraction**: Built-in parsers automatically extract phone numbers, dates, emails, currencies, and documents titles using regular expression filters.
- **Vector Database Integration**: ChromaDB stores semantic document chunks utilizing the `gemini-embedding-001` embeddings space.
- **Interactive Streamlit Web Dashboard**: Chat window with source-attribution summaries, preview cards, document telemetry, and quick question shortcuts.

---

## 📂 Component Deep Dive

The repository is modularly structured, splitting core OCR components, application layers, and configuration interfaces.

```bash
RAGDoc AI/
├── ocr_pipeline/            # Core OCR & Image Processing library
│   ├── __init__.py          # Package interface exporting major stages
│   ├── config.py            # Central dataclass configuration system
│   ├── preprocess.py        # Image preprocessors (denoise, binarize, deskew)
│   ├── text_detector.py     # Contour & EAST bounding box detectors
│   ├── gemini_ocr.py        # Gemini Vision API connector, caching, and batching
│   ├── postprocess.py       # Text normalization, entity regex, spell correction
│   └── utils.py             # File system helpers, PDF conversion, image mapping
│
├── main.py                  # CLI pipeline runner
├── rag_app.py               # Streamlit-based vector storage & Q&A dashboard
├── requirements.txt         # Project dependencies list
└── README.md                # System documentation
```

### Core Pipeline Classes

1. **[ImagePreprocessor](file:///d:/RAGDoc%20AI/ocr_pipeline/preprocess.py#L24-L321)**: Coordinates the transformation pipeline. Offers fine control over parameters such as `denoise_strength`, `clahe_clip_limit`, and `threshold_method`.
2. **[TextDetector](file:///d:/RAGDoc%20AI/ocr_pipeline/text_detector.py#L69-L300)**: Translates page pixels into bounding boxes. Uses morphological closing filters and aspect ratio thresholds to isolate paragraph blocks and line shapes.
3. **[GeminiOCR](file:///d:/RAGDoc%20AI/ocr_pipeline/gemini_ocr.py#L43-L468)**: Generates base64-encoded PNG payloads from text crop regions, submits prompts to the Gemini Vision API, handles caching, parallel execution, and token utilization safely.
4. **[TextPostProcessor](file:///d:/RAGDoc%20AI/ocr_pipeline/postprocess.py#L61-L398)**: Normalizes unicode symbols, corrects spacing around punctuation, integrates optional spell checkers (`pyspellchecker`), and extracts entities like dates, emails, and money amounts.
5. **[DocumentRAG](file:///d:/RAGDoc%20AI/rag_app.py#L33-L305)**: Standardizes document parsing, segments text into overlapping paragraphs, calls the Gemini Embedding engine, inserts chunks into ChromaDB collections, and handles similarity prompts.

---

## ⚙️ Installation & Setup

### 1. Prerequisites
- **Python**: Version 3.9 or higher.
- **Poppler**: Required by `pdf2image` to convert PDF pages into image objects.
  - **Windows**: Download the latest release from [github.com/oschwartz10612/poppler-windows/releases](https://github.com/oschwartz10612/poppler-windows/releases), extract, and add the `bin` directory to your system's PATH.
  - **macOS**: `brew install poppler`
  - **Linux (Ubuntu/Debian)**: `sudo apt-get install poppler-utils`

### 2. Setup Guide

1. Clone or download the repository to your local system:
   ```bash
   git clone https://github.com/udayrastogi0531/RAGDoc-AI.git
   cd RAGDoc-AI
   ```

2. Create and activate a python virtual environment:
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # macOS / Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```

4. Configure environment credentials:
   Create a `.env` file at the root of the project and set your Gemini API key:
   ```env
   GEMINI_API_KEY="AIzaSyYourGeminiApiKeyHere..."
   ```
   *(Get a free API key at [Google AI Studio](https://aistudio.google.com/app/apikey).)*

---

## 💻 CLI Usage Guide

You can run the OCR pipeline directly from the command line using `main.py`.

### Basic Document OCR
Extract text from an image or a PDF and view the output directly in the console:
```bash
python main.py --file input.pdf
```

### Save Output to JSON & Text File
Extract structured metadata, entities, and raw text, saving them directly to files:
```bash
python main.py --file scan.png --output results.json
```
*This command generates two files:*
1. `results.json`: Containing raw text, cleaned text, date, title, and identified entities.
2. `results.txt`: Containing the pure cleaned text layout.

### Visual Preview Mode
Display preview windows highlighting each phase of the OpenCV preprocessing (grayscaled, binarized, and deskewed stages) along with the detected text bounding boxes overlay:
```bash
python main.py --file document.pdf --preview
```

### Full-Image OCR Mode
Process the page image as a single block directly, skipping region cropping. Faster for clean, high-contrast digital documents:
```bash
python main.py --file document.pdf --full-image
```

### Advanced CLI Arguments Reference
- `--file`, `-f`: (Required) Path to the document.
- `--output`, `-o`: File path to save output results in JSON format.
- `--preview`, `-p`: Display processing step images.
- `--save-preprocessed`: Saves intermediate enhanced images as `.png` files.
- `--method`: Text detection algorithm to use (`contour` or `east`).
- `--batch-size`: Set limit of regions processed in parallel batches.
- `--log-level`: Control log output level (`DEBUG`, `INFO`, `WARNING`, `ERROR`).
- `--api-key`: Explicitly pass the Gemini API key (bypassing `.env`).

---

## 🌐 Streamlit RAG App Guide

The system includes a complete vector-search and document-chat application.

```bash
streamlit run rag_app.py
```

### Application Features & Usage Flow:

1. **Upload Document**: Use the sidebar to upload a multi-page PDF document.
2. **Process and Index**: Click **"Process Document"**. The app executes the OCR pipeline page-by-page, breaks the extracted text into paragraphs, calls the embedding API, and stores them in ChromaDB.
3. **Inspect Document Telemetry**: View document name, total pages, generated database chunks, and raw character metrics in the sidebar.
4. **Chat with your Document**:
   - Type your question in the chat bar and click **"Ask"** or press Enter.
   - The app retrieves relevant source context blocks via cosine distance matching.
   - Gemini synthesizes the final response using only context from the document.
5. **View Citations**: Expand the **"Sources"** cards below the answers to read the exact document chunks retrieved, along with page location IDs.
6. **Quick Action Shortcuts**: Click standard pre-built buttons (e.g., *"What is this document about?"*, *"Extract any dates mentioned"*) to immediately query the document.

---

## ⚙️ Configuration Options

All settings are parameterized and configurable in [ocr_pipeline/config.py](file:///d:/RAGDoc%20AI/ocr_pipeline/config.py). Key parameters include:

### Gemini API Config
- `model_name`: Gemini model used for OCR (default: `gemini-1.5-flash`).
- `temperature`: Creativity slider (default: `0.1` for deterministic OCR extraction).

### Image Preprocessing Config
- `use_grayscale`: Converts input to grayscale (default: `True`).
- `denoise_method`: Denoising algorithm (options: `gaussian`, `bilateral`, `median`).
- `threshold_method`: Binarization algorithm (options: `adaptive`, `simple`, `otsu`).
- `enable_deskew`: Straightens text automatically (default: `True`).

### OCR Performance Config
- `enable_caching`: Cache OCR results locally to save API costs (default: `True`).
- `use_multiprocessing`: Processes image crops in parallel threads (default: `True`).
- `max_workers`: Max threads utilized during region processing (default: `4`).

### Post-Processing Config
- `enable_spell_check`: Enable spell correction using dictionary matches (default: `False`).
- `extract_dates`/`extract_emails`/`extract_phones`: Regex flags for entity sorting.

---

## 📝 License & Credits

Distributed under the MIT License. See `LICENSE` for details.
Built using:
- **[Google Generative AI SDK](https://github.com/google/generative-ai-python)**
- **[OpenCV (Open Source Computer Vision)](https://opencv.org/)**
- **[ChromaDB Vector Database](https://github.com/chroma-core/chroma)**
- **[Streamlit UI Framework](https://streamlit.io/)**
