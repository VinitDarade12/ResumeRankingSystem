# resume_utils.py

def format_resume_output(resume_data):
    """Format resume data for readable output"""
    try:
        # Extract entities from the correct position in the resume data structure
        entities = resume_data[1]['entities']
        
        # Get the original text
        original_text = resume_data[0]
        
        # Format the output
        output = f"""
    Original Text (excerpt): {original_text[:200]}...
    
    Extracted Information:
    ---------------------"""
        
        # Add entities if they exist
        if entities:
            if 'NAME' in entities:
                output += f"\n    Name: {entities['NAME']}"
            if 'LOCATION' in entities:
                output += f"\n    Location: {entities['LOCATION']}"
            if 'YEARS OF EXPERIENCE' in entities:
                output += f"\n    Experience: {entities['YEARS OF EXPERIENCE']}"
            if 'SKILLS' in entities:
                skills = entities['SKILLS']
                if isinstance(skills, list):
                    skills_str = ', '.join(skills)
                else:
                    skills_str = str(skills)
                output += f"\n    Skills: {skills_str}"
        
        return output
    
    except Exception as e:
        return f"""
    Resume Text (excerpt): {str(resume_data[0])[:200]}...
    (Note: Some structured information could not be extracted)
    """

def print_metrics(metrics):
    """Print model performance metrics"""
    # print("\nModel Performance Metrics:")
    # print(f"Precision: {metrics['precision']:.3f}")
    # print(f"Recall: {metrics['recall']:.3f}")
    # print(f"F1 Score: {metrics['f1']:.3f}")

def print_ranked_resumes(ranked_resumes, num_resumes=10):
    """Print top N ranked resumes"""
    print(f"\nTop {num_resumes} Ranked Resumes:")
    for i, (idx, score, resume_data) in enumerate(ranked_resumes[:num_resumes]):
        print(f"\n{i+1}. Match Score: {score:.3f}")
        print(format_resume_output(resume_data))