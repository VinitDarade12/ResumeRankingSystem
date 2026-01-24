# main.py
from resume_ranker import ResumeRanker
from resume_utils import print_metrics, print_ranked_resumes
import traceback

def main():
    # Initialize the ranker
    ranker = ResumeRanker()
    
    # Sample job descriptions for training
    job_descriptions = [
        "Looking for a Python developer with experience in ML and NLP",
        "Data Scientist needed with strong programming and analytical skills",
        "Software Engineer with Java and SQL experience required"
    ]
    
    try:
        # Train the model
        print("Training the resume ranking model...")
        metrics = ranker.train('dataset.json', job_descriptions)
        print_metrics(metrics)
        
        while True:
            # Get job description from user
            print("\nEnter job description for ranking (or 'quit' to exit):")
            job_description = input().strip()
            
            if job_description.lower() == 'quit':
                break
            
            try:
                # Rank resumes
                print("\nRanking resumes...")
                ranked_resumes = ranker.rank_resumes(job_description)
                
                # Display results
                print_ranked_resumes(ranked_resumes, num_resumes=10)
            except Exception as e:
                print(f"Error during ranking: {str(e)}")
                print("Please try a different job description.")
                continue
            
            # Ask if user wants to continue
            print("\nWould you like to rank more resumes? (yes/no)")
            if input().lower() != 'yes':
                break
                
    except Exception as e:
        print(f"An error occurred: {str(e)}")
        print("\nDetailed error information:")
        print(traceback.format_exc())
        
    print("\nThank you for using the Resume Ranking System!")

if __name__ == "__main__":
    main()