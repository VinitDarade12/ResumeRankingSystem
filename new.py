import json
import re
import spacy
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
import nltk

# Download required NLTK data if not present
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')

# Load spaCy model
try:
    nlp = spacy.load('en_core_web_sm')
except OSError:
    from spacy.cli import download
    download("en_core_web_sm")
    nlp = spacy.load('en_core_web_sm')

class ResumeProcessor:
    def __init__(self):
        # Load SBERT model for semantic embeddings
        # Force CPU to avoid meta tensor/cuda issues on some Windows configs
        self.model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
        self.mlb = MultiLabelBinarizer()
        self.scaler = StandardScaler()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))

    def load_data(self, file_path):
        with open(file_path, 'r') as f:
            return json.load(f)

    def preprocess_text(self, text):
        # Convert to lowercase and remove special characters
        # Keep basic punctuation that might separate skills, but mostly clean matching
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        return text

    def extract_entities(self, text):
        doc = nlp(text)
        entities = {
            'PERSON': [],
            'ORG': [],
            'GPE': [],
            'SKILLS': [],
            'EDUCATION': [],
            'EXPERIENCE': []
        }

        # Extract named entities
        for ent in doc.ents:
            if ent.label_ in entities:
                entities[ent.label_].append(ent.text)

        # Extended Skills Pattern
        # Use a broad regex for common tech skills
        skills_pattern = r'\b(?:python|java|javascript|typescript|c\+\+|c#|ruby|go|rust|php|html|css|react|angular|vue|node\.js|express|django|flask|fastapi|spring|hibernate|tensorflow|pytorch|keras|scikit-learn|pandas|numpy|matplotlib|seaborn|tableau|power bi|sql|mysql|postgresql|mongodb|aws|azure|gcp|docker|kubernetes|jenkins|git|machine learning|deep learning|data science|nlp|computer vision)\b'
        skills = list(set(re.findall(skills_pattern, text.lower())))
        entities['SKILLS'].extend(skills)

        # Extract years of experience
        exp_pattern = r'\b(\d+)\s*(?:years?|yrs?)\b'
        experience = re.findall(exp_pattern, text)
        if experience:
            entities['EXPERIENCE'] = max(map(int, experience))
        else:
            entities['EXPERIENCE'] = 0

        return entities

    def process_resume(self, resume_text):
        processed_text = self.preprocess_text(resume_text)
        entities = self.extract_entities(resume_text)
        
        # Generate embedding
        # encode returns a tensor or numpy array
        embedding = self.model.encode(processed_text, convert_to_tensor=True)
        
        return {
            'processed_text': processed_text,
            'entities': entities,
            'embedding': embedding
        }

    def calculate_similarity(self, job_desc, resume_embedding):
        # Embed job description
        job_embedding = self.model.encode(self.preprocess_text(job_desc), convert_to_tensor=True)
        
        # Calculate Cosine Similarity
        # util.cos_sim returns a tensor, we need the float value
        similarity = util.cos_sim(job_embedding, resume_embedding).item()
        
        return similarity

class ResumeRanker:
    def __init__(self):
        self.processor = ResumeProcessor()
        self.processed_resumes = None
        self.raw_resumes = None

    def train(self, data_path, job_descriptions=None):
        """
        Process resumes and prepare embeddings. 
        'Training' here just means pre-computing embeddings.
        Input 'data_path' can be a filepath (str) or a list of raw resume data.
        """
        print("Loading and processing resumes...")
        try:
            # Handle both JSON file path and raw list/list-of-lists
            if isinstance(data_path, str):
                self.raw_resumes = self.processor.load_data(data_path)
            else:
                self.raw_resumes = data_path

            # Ensure consistent format
            self.processed_resumes = []
            for resume in self.raw_resumes:
                # Handle different input formats
                # Expected format from app1.py: [text, metadata_dict] or just text strings
                if isinstance(resume, list) and len(resume) > 0:
                    text = resume[0]
                elif isinstance(resume, dict):
                    text = resume.get('text', '')
                    if not text:
                         # Try looking for other common keys or dump whole dict
                         text = str(resume)
                else:
                    text = str(resume)
                
                self.processed_resumes.append(self.processor.process_resume(text))
            
            print(f"Processed {len(self.processed_resumes)} resumes.")
            # Return dummy metrics for compatibility
            return {'precision': 1.0, 'recall': 1.0, 'f1': 1.0}
            
        except Exception as e:
            print(f"Error in processing: {e}")
            raise e

    def rank_resumes(self, job_description):
        if not self.processed_resumes:
            # If no resumes, return empty list or raise error
            print("No resumes to rank.")
            return []
        
        # Calculate scores
        results = []
        
        # Extract skills from JD for matching
        jd_entities = self.processor.extract_entities(job_description)
        jd_skills = set([s.lower() for s in jd_entities['SKILLS']])
        
        for i, resume in enumerate(self.processed_resumes):
            # 1. Semantic Similarity (60%)
            similarity = self.processor.calculate_similarity(job_description, resume['embedding'])
            
            # 2. Skill Match (30%)
            resume_skills = set([s.lower() for s in resume['entities']['SKILLS']])
            if jd_skills:
                skill_match = len(jd_skills.intersection(resume_skills)) / len(jd_skills)
            else:
                skill_match = 0.0
                
            # 3. Experience Boost (10%)
            # Simple boost if experience > 0, cap at 10 years
            exp_val = resume['entities'].get('EXPERIENCE', 0)
            if isinstance(exp_val, list): exp_val = 0
            exp_score = min(exp_val / 10.0, 1.0)
            
            # Final Weighted Score
            final_score = (0.6 * similarity) + (0.3 * skill_match) + (0.1 * exp_score)
            
            results.append((i, final_score, {
                'similarity': similarity,
                'skill_match': skill_match,
                'common_skills': list(jd_skills.intersection(resume_skills))
            }))
        
        # Sort by final score
        results.sort(key=lambda x: x[1], reverse=True)
        
        # Return format: [(index, score, (raw_resume_data, debug_info))]
        # raw_resume_data is the original item from self.raw_resumes
        return [(r[0], r[1], (self.raw_resumes[r[0]], r[2])) for r in results]

if __name__ == "__main__":
    # Test code
    ranker = ResumeRanker()
    # Dummy data test
    data = ["Software Engineer with Python and SQL experience.", "Data Scientist needing ML skills."]
    ranker.train(data)
    res = ranker.rank_resumes("Looking for Python Developer")
    print("Ranking results:", res)