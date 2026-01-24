 🚀 AI-Powered Resume Ranking System

A smart resume screening tool that uses Artificial Intelligence (Sentence-BERT) to rank candidates based on job descriptions.
It goes beyond simple keyword matching by understanding the semantic meaning of skills and experience.

[Python](https://img.shields.io/badge/Python-3.10%2B-blue)
[Streamlit](https://img.shields.io/badge/Streamlit-App-ff4b4b)
[AI](https://img.shields.io/badge/AI-SBERT-orange)

🌟 Key Features

🧠 Semantic Search**: Uses `all-MiniLM-L6-v2` (Sentence-Transformers) to understand context (e.g., knows that "ML" is related to "Machine Learning").
📄 Multi-Format Support: Upload resumes in **PDF** or **JSON** format.
📊 Smart Scoring**:
       60% Semantic Similarity (AI Match)
       30% Skill Keyword Overlap
       10% Experience Boost
🔍 Interactive UI: Built with Streamlit for a clean, easy-to-use dashboard.
📈 Visual Analytics: (Optional) Visualize candidate rankings.

🛠️ Tech Stack

*   Frontend: Streamlit
*   AI/NLP: Sentence-Transformers (SBERT), Spacy, NLTK
*   Data Processing: Pandas, NumPy, PyMuPDF, PyPDF2
*   Visualization: Plotly

🚀 Installation & Setup

1.  Clone the Repository
    ```bash
    git clone https://github.com/yourusername/resume-ranker.git
    cd resume-ranker
    ```

2.  Install Dependencies
    ```bash
    pip install -r requirements.txt
    ```

3.  Download Spacy Model
    The app requires the english language model for entity extraction.
    ```bash
    python -m spacy download en_core_web_sm
    ```

▶️ Usage

1.  Run the Application
    ```bash
    streamlit run app1.py
    ```

2.  Upload Resumes
    *   Drag and drop PDF resumes into the sidebar/upload area.

3.  Enter Job Description
      Paste the job description (JD) into the text area.

4.  Rank
     Click "Start Ranking Analysis" to see the top candidates sorted by relevance.

📂 Project Structure

```
├── app1.py              # Main Streamlit application (Frontend)
├── new.py               # Core AI Logic (SBERT, ResumeProcessor)
├── resume_utils.py      # Helper functions for formatting
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
```

⚠️ Note on First Run
On the very first run, the application will download the `all-MiniLM-L6-v2` AI model (approx. 80MB). This is a one-time process.

🤝 Contributing
Contributions are welcome! Feel free to submit a Pull Request.

📄 License
This project is open-source and available under the [MIT License](LICENSE).
