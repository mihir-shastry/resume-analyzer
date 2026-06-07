from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

print("Loading embedding model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

def calculate_match_score(structured_resume, job_description: str) -> float:
    """
    Assembles a comprehensive text block from the structured Pydantic object
    and calculates semantic similarity against the target job description.
    """
    components = []
    
    # 1. Add Core Skills
    components.append("Core Technical Skills: " + ", ".join(structured_resume.core_skills))
    
    # 2. Accumulate Projects context (Name, tools used, and bullets)
    for proj in structured_resume.projects:
        proj_context = f"Project: {proj.project_name}. Built using: {', '.join(proj.tech_stack)}. Details: {' '.join(proj.description_bullets)}"
        components.append(proj_context)
        
    # 3. Accumulate Professional Experience context
    for exp in structured_resume.experience:
        exp_context = f"Role: {exp.role} at {exp.company}. Impact: {' '.join(exp.impact_bullets)}"
        components.append(exp_context)
        
    # 4. Merge into one deeply contextual representation of the candidate
    full_resume_context = " ".join(components)
    
    # 5. Math & Vector Comparison
    print("Vectorizing complete resume context...")
    resume_vector = model.encode([full_resume_context])
    job_vector = model.encode([job_description])
    
    similarity = cosine_similarity(resume_vector, job_vector)[0][0]
    
    return round(similarity * 100, 2)