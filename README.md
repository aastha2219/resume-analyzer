# AI-Powered Resume Analyzer

A professional Streamlit-based web application that analyzes PDF resumes, extracts core information (skills, text), matches with job descriptions (TF-IDF), and provides actionable improvements using a completely free local LLM (Ollama with Llama3).

## Features
- **Resume Parsing:** Extracts text from PDFs using `PyPDF2`.
- **Skill Extraction:** Uses `spaCy` NLP to isolated technical and soft skills.
- **ATS Scoring:** Computes an ATS score based on word count, sections present, and skills found.
- **Job Matching:** Calculates a Cosine Similarity match percentage using `scikit-learn`.
- **AI Insights:** Uses local `Ollama` (Llama 3) to give you a Profile Summary, Missing Skills, and Improvement Tips.
- **Data Privacy:** Everything runs locally; no data is sent to external cloud APIs.

## Prerequisites
1. **Python 3.8+**
2. **Ollama**: You must have Ollama installed and the `llama3` model downloaded.
   - Install from [ollama.com](https://ollama.com/)
   - Run: `ollama run llama3` in your terminal to download and start the model.

## Setup Instructions

1. **Clone or Extract the Project**
   Ensure you are in the `resume analyzer` directory.

2. **Create a Virtual Environment (Optional but Recommended)**
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On Mac/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the spaCy English Model**
   ```bash
   python -m spacy download en_core_web_sm
   ```

## Running the Application

1. Make sure Ollama is running in the background. If you aren't sure, open a terminal and run `ollama serve`.
2. Start the Streamlit app:
   ```bash
   streamlit run app.py
   ```
3. Open the URL provided in the terminal (usually `http://localhost:8501`).
4. Upload your PDF resume, optionally paste a Job Description, and click **Analyze Resume**.
