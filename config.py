import os

# Path to data directory
DATA_PATH = os.path.join(os.path.dirname(__file__), 'data')
# Path to output directory
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), 'output')

def read_key_from_file(key_name, key_path="OpenAI_Key.txt"):
    try:
        with open(key_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith(f"{key_name}="):
                    return line.split("=", 1)[1].strip()
        return ""
    except Exception:
        return ""

# Try to read from environment variable first, then from file
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY") or read_key_from_file("OpenAI_Key")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY") or read_key_from_file("GROQ_API_KEY")

# Ensure the environment variable is set for Groq client compatibility
if GROQ_API_KEY and not os.environ.get("GROQ_API_KEY"):
    os.environ["GROQ_API_KEY"] = GROQ_API_KEY

# Default sample size
SAMPLE_SIZE = None

# Additional config for model_interface.py compatibility
OPENAI_MODEL = "qwen/qwen2.5-vl-7b"
REQUEST_TIMEOUT = 60
MAX_RETRIES = 50
RETRY_DELAY = 5
OUTPUT_PATH = "outputs"
SAMPLE_SIZE = None

# NLTK resources to download (for utils.py)
NLTK_DOWNLOADS = [
    'punkt_tab',
    'wordnet',
    'omw-1.4',
    'stopwords',
]