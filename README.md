# RAGDoc AI 🚀

RAGDoc AI is an Optical Character Recognition (OCR) and Retrieval-Augmented Generation (RAG) pipeline designed to extract text from images and PDF documents, and turn them into searchable, queryable assets. 

This project uses Google's **Gemini Vision API** for intelligent text extraction, and features a user-friendly application interface built with **Streamlit** to answer questions directly from your own documents.

## Project Structure

`	ext
RAGDoc AI/
│
├── ocr_pipeline/            # Core OCR & Image Processing codebase
│   ├── config.py            # Centralized settings and credentials pipeline
│   ├── preprocess.py        # Image enhancement (resizing, denoising, contrast)
│   ├── text_detector.py     # Detects text regions in preparation for OCR
│   ├── gemini_ocr.py        # Connects with Gemini Vision API for extraction
│   ├── postprocess.py       # Cleans and structures the extracted text
│   └── utils.py             # Helper tools for logic mapping
│
├── main.py                  # CLI Entry point for extracting text via the terminal
├── rag_app.py               # Streamlit application for end-to-end RAG workflow
├── requirements.txt         # Project dependencies
└── README.md                # Project documentation
`

## Features
- **Intelligent Preprocessing**: Cleans and normalizes images for higher OCR accuracy.
- **Gemini Vision OCR**: Uses the power of Google's foundational models to recognize not just text but structure.
- **Post-Processing**: Formats and corrects the output so it's ready for downstream tasks.
- **RAG Dashboard**: Ingest whole PDFs, extract text computationally, and chat with them using `rag_app.py`.

## Installation

1. **Clone or navigate** to the project directory.
2. **Create a virtual environment (optional but recommended):**
    `ash
    python -m venv venv
    venv\Scripts\activate      # Windows
    source venv/bin/activate   # Mac/Linux
    `
3. **Install Dependencies:**
    `ash
    pip install -r requirements.txt
    `
4. **Set Up Credentials:**
    Create a `.env` file at the root of the project with your Gemini API key:
    `env
    GEMINI_API_KEY="your-api-key-here"
    `

## Usage

### 💻 Using the CLI Pipeline
You can process items natively through the command line logic via `main.py`:

`ash
# Process an image or PDF
python main.py --file document.pdf

# Save structured OCR results to a custom JSON destination
python main.py --file input.jpg --output results.json

# Preview the processing steps visually
python main.py --file document.pdf --preview
`

### 🌐 Interacting with the RAG Streamlit App
To launch the interactive Q&A workflow:

`ash
streamlit run rag_app.py
`
This will open a web application locally where you can upload documents and instantly engage in a chat interface with the knowledge from those PDFs.
