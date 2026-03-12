from dotenv import load_dotenv
import os

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

MODEL = "gpt-4o"
MAX_TOKENS = 4000

THEMES = [
    "Geopolitics",
    "Economics",
    "Energy & Commodities",
    "Technology",
    "Military & Defense",
    "Financial Markets",
    "Industrial Transformation",
]
