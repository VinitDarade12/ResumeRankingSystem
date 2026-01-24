# resume_processor.py
import json
import re
import spacy
import numpy as np
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
import nltk

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)

# Load spaCy model
nlp = spacy.load('en_core_web_sm')

# resume_processor.py
# (Previous imports remain the same)

class ResumeProcessor:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=1000)
        self.mlb = MultiLabelBinarizer()
        self.scaler = StandardScaler()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Common skills keywords
        self.skills_keywords = {
            'programming': ['python', 'java', 'javascript', 'c++', 'ruby', 'php', 'sql'],
            'frameworks': ['django', 'flask', 'react', 'angular', 'vue', 'spring'],
            'databases': ['mysql', 'postgresql', 'mongodb', 'oracle', 'sql server'],
            'tools': ['git', 'docker', 'kubernetes', 'jenkins', 'aws', 'azure'],
            'soft_skills': ['leadership', 'communication', 'teamwork', 'problem solving']
        }

    def extract_entities(self, text):
        """
        Extract relevant entities (skills, experience, etc.) from resume text
        
        Args:
            text (str): Resume text
        
        Returns:
            dict: Dictionary containing extracted entities
        """
        entities = {
            'SKILLS': [],
            'EXPERIENCE': 0
        }
        
        # Convert text to lowercase for matching
        text_lower = text.lower()
        
        # Extract skills
        for category, skills in self.skills_keywords.items():
            for skill in skills:
                if skill in text_lower:
                    entities['SKILLS'].append(skill)
        
        # Extract years of experience
        experience_patterns = [
            r'(\d+)\+?\s*years?\s+(?:of\s+)?experience',
            r'(\d+)\+?\s*years?\s+(?:of\s+)?work experience',
            r'worked\s+(?:for\s+)?(\d+)\+?\s*years?'
        ]
        
        for pattern in experience_patterns:
            matches = re.findall(pattern, text_lower)
            if matches:
                # Take the highest number of years mentioned
                years = max([int(match) for match in matches])
                entities['EXPERIENCE'] = max(entities['EXPERIENCE'], years)
        
        # Add education level if found
        education_levels = {
            'phd': 4,
            'masters': 3,
            'bachelor': 2,
            'associate': 1
        }
        
        for level, value in education_levels.items():
            if level in text_lower:
                entities['EDUCATION_LEVEL'] = value
                break
        
        return entities

    def load_data(self, file_path):
        """Load resume data from JSON file"""
        with open(file_path, 'r') as f:
            return json.load(f)

    def preprocess_text(self, text):
        """Preprocess the resume text by cleaning and normalizing it"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and extra whitespace
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        
        # Tokenize and remove stopwords
        tokens = text.split()
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens 
                 if token not in self.stop_words]
        
        # Join tokens back into text
        return ' '.join(tokens)

    def process_resume(self, resume_data):
        """Process a single resume"""
        # Check if resume_data is a string or already structured
        if isinstance(resume_data, str):
            text = resume_data
        else:
            text = resume_data  # Assuming the text is the first element
        
        processed_text = self.preprocess_text(text)
        entities = self.extract_entities(text)
        
        return {
            'processed_text': processed_text,
            'entities': entities,
            'original_text': text
        }

    def extract_features(self, processed_resumes):
        """Extract features from processed resumes"""
        # Text features
        text_features = self.vectorizer.fit_transform([r['processed_text'] for r in processed_resumes])
        
        # Skills features
        skills = [r['entities'].get('SKILLS', []) for r in processed_resumes]
        skills_features = self.mlb.fit_transform(skills)
        
        # Experience features
        experience = [[r['entities'].get('EXPERIENCE', 0)] for r in processed_resumes]
        experience_features = self.scaler.fit_transform(experience)
        
        # Combine all features
        return np.hstack((
            text_features.toarray(),
            skills_features,
            experience_features
        ))
        return features

        

    def calculate_similarity(self, job_desc, resume_text):
        job_desc_processed = self.preprocess_text(job_desc)
        resume_processed = self.preprocess_text(resume_text)
        tfidf_matrix = self.vectorizer.fit_transform([job_desc_processed, resume_processed])
        return (tfidf_matrix * tfidf_matrix.T).toarray()[0][1]