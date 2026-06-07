import pdfplumber
import re

def clean_extracted_text(raw_text: str) -> str:
    text = re.sub(r'[^\x00-\x7F]+', ' ', raw_text)
    text = re.sub(r'\n+', '\n', text)
    text = re.sub(r' +', ' ', text)
    return text.strip()

def extract_text_from_resume(pdf_path: str) -> str:
    full_text = ""
    
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text(layout=True) 
                
                if page_text:
                    full_text += page_text + "\n"
                    
        cleaned_text = clean_extracted_text(full_text)
        return cleaned_text
        
    except FileNotFoundError:
        print(f"Error: Could not find file at {pdf_path}")
        return ""
    except Exception as e:
        print(f"An error occurred during PDF parsing: {e}")
        return ""

if __name__ == "__main__":
    sample_resume_path = "resume (2).pdf" 
    
    extracted_string = extract_text_from_resume(sample_resume_path)
    print("--- EXTRACTED RESUME TEXT ---")
    print(extracted_string)