import streamlit as st
import fitz  # PyMuPDF for PDF extraction
import json
from new import ResumeRanker  # Import your ranking system

def extract_text_from_pdf(pdf_file):
    doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
    text = "\n".join([page.get_text("text") for page in doc])
    return text

def main():
    st.title("📄 Resume Ranking System")
    
    job_description = st.text_area("Enter Job Description:")
    uploaded_files = st.file_uploader("Upload Resumes (PDF format, multiple)", type=["pdf"], accept_multiple_files=True)
    
    if st.button("Process Resumes") and job_description and uploaded_files:
        ranker = ResumeRanker()
        
        # Extract text from PDFs
        resumes_data = []
        for file in uploaded_files:
            text = extract_text_from_pdf(file)
            resumes_data.append((text,))  # Format as tuple to match backend
        
        # Save as JSON format for compatibility
        with open("temp_resumes.json", "w") as f:
            json.dump(resumes_data, f)
        
        # Train model with sample job descriptions
        sample_jobs = [job_description]  # Using only one JD for now
        metrics = ranker.train("temp_resumes.json", sample_jobs)
        
        # Rank resumes
        ranked_resumes = ranker.rank_resumes(job_description)
        
        st.subheader("🏆 Ranked Resumes")
        for i, (idx, score) in enumerate(ranked_resumes[:5]):
            st.write(f"{i+1}. **Resume {idx+1}** - Score: {score:.3f}")
            
        st.success("Ranking Complete! ✅")

if __name__ == "__main__":
    main()
