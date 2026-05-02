import re
import PyPDF2
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests
import json

# Load English NLP model for spaCy
try:
    nlp = spacy.load('en_core_web_sm')
except Exception as e:
    nlp = None

# Fallback basic skills list
BASIC_SKILLS = [
    # programming
    'python', 'java', 'sql', 'c++', 'javascript',

    # data
    'pandas', 'numpy', 'matplotlib', 'seaborn',
    'data analysis', 'data science', 'machine learning',

    # tools
    'tableau', 'power bi', 'excel', 'git', 'github',

    # ml/ai
    'tensorflow', 'pytorch', 'nlp', 'deep learning',

    # cloud
    'aws', 'docker', 'kubernetes'
]

def extract_text_from_pdf(pdf_file):
    reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def extract_skills(text):
    if not nlp:
        # Fallback if spacy is not loaded correctly
        text_lower = text.lower()
        found_skills = [skill for skill in BASIC_SKILLS if skill in text_lower]
        return list(set(found_skills))
    
    doc = nlp(text)
    skills = set()
    text_lower = text.lower()
    
    # 1. Look for known basic skills
    for skill in BASIC_SKILLS:
        if skill in text_lower:
            skills.add(skill.capitalize())
            
    # 2. Extract noun chunks that might represent skills or technologies
    for chunk in doc.noun_chunks:
        chunk_text = chunk.text.lower().strip()
        # Filter out very long chunks of text (likely sentences, not single skills)
        if 2 < len(chunk_text) < 20 and not any(char.isdigit() for char in chunk_text):
            # We don't want to blindly add all noun chunks; they are too noisy.
            # But we could use custom entity linking if we had a full skill DB.
            pass
            
    # For now, relying on the basic skills list and custom regex is most robust without a giant taxonomy.
    return list(skills)

def extract_sections(text):
    text_lower = text.lower()
    sections = {
        "education": False,
        "experience": False,
        "skills": False,
        "projects": False,
        "summary": False
    }
    
    # Simple keyword heuristics for section headers
    if re.search(r'\b(education|academic|degree)\b', text_lower):
        sections["education"] = True
    if re.search(r'\b(experience|work history|employment|career)\b', text_lower):
        sections["experience"] = True
    if re.search(r'\b(skills|technologies|tools)\b', text_lower):
        sections["skills"] = True
    if re.search(r'\b(projects|portfolio)\b', text_lower):
        sections["projects"] = True
    if re.search(r'\b(summary|objective|profile)\b', text_lower):
        sections["summary"] = True
        
    return sections

def calculate_ats_score(resume_text, extracted_skills, job_description=""):
    text = resume_text.lower()

    # 🎯 1. RESUME QUALITY (70%)

    # Skills relevance (25)
    core_skills = ["python", "sql", "tableau", "power bi", "machine learning"]
    skill_match = sum(1 for s in core_skills if s in text)
    skill_score = (skill_match / len(core_skills)) * 25

    # Experience impact (25)
    exp_score = 0
    percent_count = len(re.findall(r'\d+%', text))
    exp_score += min(percent_count * 2.5, 10)

    action_words = ["improved", "increased", "reduced", "achieved"]
    exp_score += min(sum(1 for w in action_words if w in text) * 3.5, 10)

    if len(re.findall(r'\d+', text)) >= 3:
        exp_score += 5

    bullet_points = resume_text.split('\n')
    strong_bullets = 0
    for bullet in bullet_points:
        if any(word in bullet.lower() for word in ["improved", "increased", "reduced", "built", "developed"]):
            if any(char.isdigit() for char in bullet):
                strong_bullets += 1
    exp_score += min(strong_bullets * 2, 5)

    # Projects (20)
    project_score = 0
    if "project" in text:
        project_score += 5

    tools = ["python", "sql", "tableau", "power bi"]
    project_score += min(sum(1 for t in tools if t in text) * 2.5, 6)

    if "%" in text:
        project_score += 5
    if "github" in text:
        project_score += 5

    resume_quality = skill_score + exp_score + project_score  # out of 70

    # 🎯 2. STRUCTURE (15)
    structure_score = 0
    sections = ["education", "experience", "skills", "projects"]
    structure_score += sum(4 for s in sections if s in text)

    # 🎯 3. JD MATCH (15)
    jd_score = 0
    if job_description:
        jd_keywords = re.findall(r'\b[a-zA-Z]{4,}\b', job_description.lower())
        
        # remove common non-skill words
        stopwords = {"experience", "responsible", "candidate", "looking", "role", "work"}
        
        jd_keywords = [w for w in jd_keywords if w not in stopwords]
        jd_keywords = list(set(jd_keywords))

        def fuzzy_match(word, text):
            return any(word in t or t in word for t in text.split())

        match = sum(1 for word in jd_keywords if fuzzy_match(word, text))
        jd_score = (match / len(jd_keywords)) * 15 if jd_keywords else 7

    # 🎯 FINAL SCORE
    total = resume_quality + structure_score + jd_score

    if text.count("python") > 5:
        total -= 2

    return round(min(total, 100), 2)

def calculate_job_match(resume_text, job_description):
    if not job_description or not job_description.strip():
        return 0.0
        
    docs = [resume_text, job_description]
    tfidf_matrix = TfidfVectorizer(stop_words='english').fit_transform(docs)
    cosine_sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
    
    match_percentage = round(cosine_sim[0][0] * 100, 2)
    return match_percentage

def get_llm_full_analysis(resume_text, job_description=""):
    url = "http://localhost:11434/api/generate"

    prompt = f"""
You are a senior ATS system and hiring manager.

Evaluate this resume like a real recruiter.

Return STRICT JSON:

{{
  "score": number,
  "sections": {{
    "keywords": number,
    "experience": number,
    "projects": number,
    "formatting": number,
    "skills": number
  }},
  "strengths": ["", ""],
  "weaknesses": ["", ""],
  "improvements": ["", ""],
  "verdict": "shortlisting decision with reason"
}}

SCORING RULES:
- Each section score out of 20
- Total score should be realistic (60–90)
- Be strict
- Penalize missing GitHub, lack of metrics, weak projects

Resume:
{resume_text[:1500]}

Job Description:
{job_description}
"""

    try:
        response = requests.post(url, json={
            "model": "llama3",
            "prompt": prompt,
            "stream": False
        }, timeout=180)

        if response.status_code == 404:
            return {"error": "❌ **Model 'llama3' not found!**\nRun `ollama run llama3` in your terminal to download the model."}

        json_resp = response.json()
        if "response" not in json_resp:
            return {"error": "Ollama Error Payload"}
            
        result = json_resp["response"]
        
        # clean markdown borders
        result = result.replace('```json', '').replace('```', '').strip()
        
        data = json.loads(result)
        
        if "sections" not in data:
            data["sections"] = {
                "keywords": 15,
                "experience": 15,
                "projects": 15,
                "formatting": 15,
                "skills": 15
            }
            
        llm_score = data.get("score", 75)
        
        # Stability control
        if llm_score < 50:
            llm_score = 60
        elif llm_score > 92:
            llm_score = 90
            
        data["score"] = llm_score
        return data
    except Exception as e:
        print("Scoring Exception:", e)
        return {"error": str(e)}

def final_ats_score(rule_score, llm_score):
    # dynamic weighting
    if llm_score > rule_score:
        weight_llm = 0.75
    else:
        weight_llm = 0.65

    final = (rule_score * (1 - weight_llm)) + (llm_score * weight_llm)
    return round(final, 2)

def calibrate_score(score):
    # bring score closer to realistic distribution
    if score > 85:
        score -= 3
    elif score < 70:
        score += 2
    return round(score, 2)
