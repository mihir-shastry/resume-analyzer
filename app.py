import streamlit as st
import tempfile
import os

from ingestion import extract_text_from_resume
from analyzer import analyze_with_gemma
from matcher import calculate_match_score

st.set_page_config(page_title="AI Resume Analyzer", page_icon="📄", layout="wide")
st.title("Resume Analyzer")
st.markdown("Upload your resume and a target job description to get a semantic match score and structured data extraction powered by **Gemma 4 E4B**.")

col1, col2 = st.columns([1, 1])
with col1:
    st.subheader("1. Upload Resume")
    uploaded_file = st.file_uploader("Upload your resume (PDF)", type=["pdf"])

with col2:
    st.subheader("2. Target Job Description")
    job_description = st.text_area(
        "Paste the job description here...", 
        height=150,
        placeholder="e.g., Software Engineering Intern - Must have Python, C++, and Machine Learning experience..."
    )

if st.button("🚀 Analyze Resume", type="primary", use_container_width=True):
    if uploaded_file is None:
        st.error("Please upload a PDF resume first!")
    elif not job_description.strip():
        st.error("Please paste a job description to match against.")
    else:
        with st.spinner("Step 1: Reading PDF Layout..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name    
            raw_text = extract_text_from_resume(tmp_path)
            os.remove(tmp_path)
            
        if not raw_text:
            st.error("Failed to extract text from the PDF.")
        else:
            with st.spinner("Step 2: Extracting data with Gemma 4 E4B (This takes about 30-90 seconds)..."):
                structured_resume = analyze_with_gemma(raw_text)  
            with st.spinner("Step 3: Calculating Semantic Match..."):
                match_score = calculate_match_score(structured_resume, job_description)
            st.divider()
            st.header(f"Results for {structured_resume.candidate_name}")
            st.metric(label="Semantic Match Score", value=f"{match_score}%")
            st.progress(float(match_score / 100))
            st.subheader("🧠 Extracted Core Skills")
            st.write(", ".join(structured_resume.core_skills))
            st.subheader("💻 Key Projects")
            for proj in structured_resume.projects:
                with st.expander(f"{proj.project_name}"):
                    st.markdown(f"**Tech Stack:** {', '.join(proj.tech_stack)}")
                    for bullet in proj.description_bullets:
                        st.markdown(f"- {bullet}")
            st.subheader("🏢 Experience")
            for exp in structured_resume.experience:
                with st.expander(f"{exp.role} @ {exp.company}"):
                    for bullet in exp.impact_bullets:
                        st.markdown(f"- {bullet}")
            
            st.success("Analysis Complete!")