from pathlib import Path
from langchain_text_splitters import Language

# Gdzie zapiszemy bazę wektorową na dysku
CHROMA_PATH = Path("./chroma_db")
COLLECTION_NAME = "codebase"

# Modele w Ollamie
EMBED_MODEL = "bge-m3"
CHAT_MODEL = "qwen2.5-coder:7b"

# Jakie rozszerzenia plików nas interesują i jakim językiem je ciąć
SUPPORTED_EXTENSIONS = {
    ".py": Language.PYTHON,
    ".cpp": Language.CPP,
    ".h": Language.CPP,
    ".c": Language.C,
    ".swift": Language.SWIFT,
    ".js": Language.JS,
    ".ts": Language.TS,
    ".html": Language.HTML,
}

# Foldery, które ignorujemy (śmieci, biblioteki, git)
IGNORED_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__",
    "build", "dist", ".idea", ".vscode", "chroma_db"
}