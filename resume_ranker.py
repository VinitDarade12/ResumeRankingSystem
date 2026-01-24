# resume_ranker.py
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score
import numpy as np
from resume_processor import ResumeProcessor

class ResumeRanker:
    def __init__(self):
        self.processor = ResumeProcessor()
        self.model = RandomForestClassifier(n_estimators=200, random_state=42)
        self.feature_matrix = None
        self.processed_resumes = None
        self.raw_resumes = None

    def train(self, data_path, job_descriptions):
        """Train the ranking model"""
        print("Loading and processing resumes...")
        self.raw_resumes = self.processor.load_data(data_path)
        self.processed_resumes = [self.processor.process_resume(resume[0]) 
                                for resume in self.raw_resumes]
        
        print("Extracting features...")
        self.feature_matrix = self.processor.extract_features(self.processed_resumes)
        
        # Generate synthetic rankings based on similarity
        print("Calculating initial rankings...")
        rankings = []
        for resume in self.processed_resumes:
            resume_scores = []
            for job_desc in job_descriptions:
                similarity = self.processor.calculate_similarity(
                    job_desc, resume['processed_text']
                )
                resume_scores.append(similarity)
            rankings.append(np.mean(resume_scores))
        
        # Convert to binary classification problem
        threshold = np.percentile(rankings, 75)
        y = (np.array(rankings) >= threshold).astype(int)
        
        # Split data and train
        print("Training model...")
        X_train, X_test, y_train, y_test = train_test_split(
            self.feature_matrix, y, test_size=0.2, random_state=42
        )
        
        self.model.fit(X_train, y_train)
        
        # Calculate metrics
        y_pred = self.model.predict(X_test)
        metrics = {
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred)
        }
        
        return metrics

    def rank_resumes(self, job_description):
        """Rank resumes based on job description"""
        if self.feature_matrix is None:
            raise ValueError("Model not trained yet! Please train the model first.")
        
        # Calculate similarities
        similarities = [
            self.processor.calculate_similarity(job_description, resume['processed_text'])
            for resume in self.processed_resumes
        ]
        
        # Get model predictions
        predictions = self.model.predict_proba(self.feature_matrix)[:, 1]
        
        # Combine scores (70% model prediction, 30% similarity)
        final_scores = 0.7 * predictions + 0.3 * np.array(similarities)
        
        # Sort by final scores
        ranked_indices = np.argsort(final_scores)[::-1]
        
        return [(i, final_scores[i], self.raw_resumes[i]) for i in ranked_indices]