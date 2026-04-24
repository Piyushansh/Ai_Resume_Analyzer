import os
import json
import google.generativeai as genai
from dotenv import load_dotenv

# Load the API key from a dotenv file (if present).
# `load_dotenv()` without arguments reads the first `.env` file found in the current
# working directory or any parent.  When you run uvicorn from the project root this
# will succeed if the `.env` is in the same folder.  Placing the file inside `venv/`
# (as the original repro did) means it won't be discovered, which is why you saw the
# "No API_KEY or ADC" error even though the key was defined.
#
# We still load generically but warn if nothing is loaded so the developer notices.
from dotenv import load_dotenv, find_dotenv
dotenv_path = find_dotenv(usecwd=True)
if dotenv_path:
    load_dotenv(dotenv_path)
else:
    # no .env found; the app may still work if env vars are set externally
    print("[warning] no .env file found; ensure GEMINI_API_KEY is set in the environment")

# Try both GEMINI_API_KEY (preferred) and GOOGLE_API_KEY (used by some examples)
api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

if not api_key:
    # fail fast with a clear message so the service doesn't start in a broken state
    raise RuntimeError(
        "No Gemini API key found.\n"
        "Please set the GEMINI_API_KEY environment variable or create a .env file in the "
        "project root (not inside `venv/`).\n"
        "You may also set GOOGLE_API_KEY for compatibility."
    )

# configure the SDK with the key we found
genai.configure(api_key=api_key)

# After configuration, query the API for the models visible to this key.  This
# helps detect when the project simply doesn't have access to a given model,
# which is the root cause of the 404 errors you were seeing.
available_models = genai.list_models()
model_names = [m.name for m in available_models]
print(f"[info] models available to this key: {model_names}")

# pick a model based on environment or fall back to a supported one
requested = os.getenv("GENAI_MODEL")
if requested and requested not in model_names:
    print(f"[warning] requested model '{requested}' not available; ignoring it")
    requested = None

if requested:
    chosen = requested
else:
    # pick first model that supports the generateContent method
    chosen = None
    for m in available_models:
        methods = getattr(m, "supported_methods", []) or []
        if "generateContent" in methods:
            chosen = m.name
            break
    if not chosen and model_names:
        # if we couldn't inspect supported_methods, just take the first name
        chosen = model_names[0]

if not chosen:
    raise RuntimeError(
        "No usable model could be determined. Available models: " + ", ".join(model_names)
    )

print(f"[info] using model '{chosen}' for generation")
model = genai.GenerativeModel(chosen)

def analyze_resume_with_llm(resume_text: str):
    """Sends resume text to the LLM and requests structured JSON feedback."""
    
    prompt = f"""
    You are an expert technical recruiter. Analyze the following resume text.
    
    Provide your response STRICTLY as a valid JSON object with the following structure. Do not include markdown code blocks or any other text outside the JSON.
    {{
        "candidate_summary": "A brief 2-sentence summary of the candidate's profile.",
        "resume_feedback": {{
            "strengths": ["list of 2-3 strong points"],
            "weaknesses": ["list of 2-3 areas to improve"],
            "formatting_tips": "1 actionable tip for structuring the resume better"
        }},
        "recommended_jobs": [
            {{
                "role": "Job Title (e.g., Frontend Developer, Backend Engineer, System Design Engineer)",
                "match_reason": "Why this resume fits this role",
                "missing_skills_to_learn": ["1-2 skills they should learn to be a perfect fit"]
            }}
        ]
    }}
    
    Resume Text to Analyze:
    {resume_text}
    """
    
    try:
        response = model.generate_content(prompt)
        response_text = response.text.strip()
        
        # Strip markdown formatting if the LLM includes it
        if response_text.startswith("```json"):
            response_text = response_text[7:-3]
        elif response_text.startswith("```"):
             response_text = response_text[3:-3]
             
        return json.loads(response_text)
        
    except json.JSONDecodeError:
        return {"error": "The AI did not return a valid JSON format. Please try again."}
    except Exception as e:
        # If the model was not found, attempt a safe fallback before failing completely
        error_msg = str(e)
        if "404" in error_msg and model_name != "text-bison-001":
            try:
                fallback = genai.GenerativeModel("text-bison-001")
                response = fallback.generate_content(prompt)
                response_text = response.text.strip()
                if response_text.startswith("```json"):
                    response_text = response_text[7:-3]
                elif response_text.startswith("```"):
                    response_text = response_text[3:-3]
                return json.loads(response_text)
            except Exception:
                # ignore and fall through to return the original error
                pass
        return {"error": f"Failed to analyze resume with LLM: {error_msg}"}