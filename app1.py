
# app1.py
import streamlit as st
import os
import json
import PyPDF2
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from new import ResumeRanker  # Changed to import from new.py where we refactored
from resume_utils import format_resume_output

# Set page config FIRST
st.set_page_config(page_title="AI Resume Ranker", page_icon="🚀", layout="wide")

# Custom CSS for nicer UI
st.markdown("""
<style>
    .main {
        background-color: #f5f7f9;
        font-family: 'Inter', sans-serif;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 1rem;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background-color: #45a049;
        transform: scale(1.02);
    }
    .highlight {
        color: #2e7d32;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

class ResumeApp:
    def __init__(self):
        # Initialize session state for the ranker to avoid reloading model
        if 'ranker' not in st.session_state:
            st.session_state.ranker = ResumeRanker()
        self.ranker = st.session_state.ranker
        self.upload_folder = "uploaded_resumes"
        self.ensure_upload_folder()
        
    def ensure_upload_folder(self):
        if not os.path.exists(self.upload_folder):
            os.makedirs(self.upload_folder)
            
    def extract_text_from_pdf(self, pdf_file):
        try:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            return text
        except Exception as e:
            st.error(f"Error processing PDF: {str(e)}")
            return None

    def process_uploaded_files(self, uploaded_files):
        processed_resumes = []
        for uploaded_file in uploaded_files:
            if uploaded_file.name.endswith('.pdf'):
                text = self.extract_text_from_pdf(uploaded_file)
                if text:
                    processed_resumes.append([text, {"entities": {
                        "NAME": uploaded_file.name,
                        "FILE_PATH": uploaded_file.name
                    }}])
            elif uploaded_file.name.endswith('.json'):
                try:
                    resumes_data = json.load(uploaded_file)
                    processed_resumes.extend(resumes_data)
                except Exception as e:
                    st.error(f"Error JSON: {str(e)}")
        return processed_resumes

def main():
    app = ResumeApp()
    
    # Header
    col1, col2 = st.columns([3, 1])
    with col1:
        st.title("🚀 AI-Powered Resume Ranker")
        st.markdown("### Intelligent Matching with Semantic Search & Skill Analysis")
    with col2:
        st.image("https://cdn-icons-png.flaticon.com/512/3850/3850285.png", width=100)

    # Main Layout
    left_col, right_col = st.columns([1, 1.5], gap="large")

    with left_col:
        st.subheader("📂 Upload Resumes")
        st.write("---")
        uploaded_files = st.file_uploader("Drop PDF or JSON files here", type=['pdf', 'json'], accept_multiple_files=True)
        
        st.write(" ") # Spacer
        
        st.subheader("💼 Job Description")
        st.write("---")
        job_description = st.text_area("Paste the specialized job requirements...", height=200)
        
        st.write(" ") # Spacer
        rank_btn = st.button("start Ranking Analysis", use_container_width=True)

    with right_col:
        if rank_btn:
            if not uploaded_files or not job_description:
                st.warning("Please upload resumes and enter a job description.")
            else:
                with st.spinner("🧠 AI is analyzing contents and computing embeddings..."):
                    # Process Files
                    data = app.process_uploaded_files(uploaded_files)
                    
                    if data:
                        # Train (Process)
                        app.ranker.train(data)
                        
                        # Rank
                        results = app.ranker.rank_resumes(job_description)
                        
                        # Display Results
                        st.subheader(f"🏆 Top Candidates ({len(results)} analyzed)")
                        
                        # Top Candidate Highlight
                        if results:
                            top_candidate = results[0]
                            st.success(f"**Top Match:** {top_candidate[2][0][1]['entities']['NAME']} (Score: {top_candidate[1]:.2%})")

                        # Create Metrics DataFrame
                        res_data = []
                        for rank, (idx, score, details) in enumerate(results[:20]):
                            # details structure: (raw_resume_tuple, debug_dict)
                            raw_resume = details[0]
                            debug_info = details[1]
                            name = raw_resume[1]['entities'].get('NAME', f"Resume {idx}")
                            
                            res_data.append({
                                "Rank": rank + 1,
                                "Name": name,
                                "Total Score": float(f"{score:.2f}"),
                                "Semantic Match": float(f"{debug_info['similarity']:.2f}"),
                                "Skill Match": float(f"{debug_info['skill_match']:.2f}")
                            })
                        
                        df = pd.DataFrame(res_data)
                        
                        # Chart
                        fig = px.bar(df, x="Total Score", y="Name", orientation='h', 
                                     color="Semantic Match", title="Ranking Overview",
                                     hover_data=["Skill Match"], template="plotly_white")
                        fig.update_layout(yaxis={'categoryorder':'total ascending'})
                        st.plotly_chart(fig, use_container_width=True)

                        # Detailed List
                        for i, (idx, score, details) in enumerate(results[:10]):
                            raw_resume = details[0]
                            debug_info = details[1]
                            name = raw_resume[1]['entities'].get('NAME', 'Candidate')
                            
                            with st.expander(f"#{i+1} {name} - Score: {score:.2%}"):
                                c1, c2, c3 = st.columns(3)
                                c1.metric("Similarity", f"{debug_info['similarity']:.2%}")
                                c2.metric("Skill Match", f"{debug_info['skill_match']:.2%}")
                                c3.metric("Experience", f"{raw_resume[1]['entities'].get('EXPERIENCE', 0)} Years")
                                
                                if debug_info['common_skills']:
                                    st.write("**Matching Skills:**")
                                    st.write(", ".join([s.title() for s in debug_info['common_skills']]))
                                
                                st.text("Preview:")
                                st.caption(raw_resume[0][:400] + "...")

    # Sidebar info
    with st.sidebar:
        st.info("ℹ️ **How it works**")
        st.markdown("""
        1. **Embeddings**: Converts text to vector numbers using `all-MiniLM-L6-v2`.
        2. **Semantic Search**: Finds meaning overlap (e.g. 'ML' matches 'Machine Learning').
        3. **Skill Scoring**: Checks for exact skill matches on top.
        """)
        st.markdown("---")
        st.caption("v2.0 Enhanced Edition")

if __name__ == "__main__":
    main()
