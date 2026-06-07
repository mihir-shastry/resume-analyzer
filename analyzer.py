import instructor
from openai import OpenAI
from pydantic import BaseModel
from typing import List
from ingestion import extract_text_from_resume

class ExperienceItem(BaseModel):
    company: str
    role: str
    impact_bullets: List[str]

class ProjectItem(BaseModel):
    project_name: str
    tech_stack: List[str]
    description_bullets: List[str]

class ExtractedResume(BaseModel):
    candidate_name: str
    core_skills: List[str]
    experience: List[ExperienceItem]
    projects: List[ProjectItem]

client = instructor.from_openai(
    OpenAI(
        base_url="http://localhost:1234/v1",
        api_key="lm-studio",
    ),
    mode=instructor.Mode.JSON_SCHEMA,
)

def analyze_with_gemma(resume_text: str) -> ExtractedResume:
    print("Sending text to local Gemma-4-E4B in LM Studio...")
    
    response = client.chat.completions.create(
        model="google/gemma-4-e4b",
        response_model=ExtractedResume,
        messages=[
            {
                "role": "system", 
                "content": "<|think|> You are an expert technical recruiter and resume parser. Extract the provided text exactly into the required JSON schema. Do not hallucinate skills or experience."
            },
            {
                "role": "user", 
                "content": f"Please parse this resume text:\n\n{resume_text}"
            }
        ],
        max_retries=2
    )
    return response

if __name__ == "__main__":
    resume_path = "Resume_MihirShastry.pdf"
    raw_text = extract_text_from_resume(resume_path)
    
    if raw_text:
        structured_resume = analyze_with_gemma(raw_text)
        print("\n--- GEMMA 4 E4B STRUCTURED OUTPUT ---")
        print(structured_resume.model_dump_json(indent=4))