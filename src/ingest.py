import sys
import shutil
from pathlib import Path
import ollama
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBED_MODEL,
    SUPPORTED_EXTENSIONS,
    IGNORED_DIRS,
)


def get_code_files(repo_path: Path) -> list[Path]:

    files = []
    for path in repo_path.rglob("*"):
      
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        if path.is_file() and path.suffix in SUPPORTED_EXTENSIONS:
            files.append(path)
    return files


def split_file_with_lines(file_path: Path, repo_root: Path) -> list[dict]:

    language = SUPPORTED_EXTENSIONS[file_path.suffix]
    content = file_path.read_text(encoding="utf-8", errors="ignore")

    if not content.strip():
        return []


    splitter = RecursiveCharacterTextSplitter.from_language(
        language=language,
        chunk_size=1000,
        chunk_overlap=150,
    )

    chunks = splitter.split_text(content)
    results = []
    search_start = 0

    for idx, chunk in enumerate(chunks):
        pos = content.find(chunk, search_start)
        if pos == -1:
            pos = content.find(chunk)

        start_line = content[:pos].count("\n") + 1
        end_line = start_line + chunk.count("\n")
        search_start = max(0, pos + len(chunk) - 200)

        rel_path = str(file_path.relative_to(repo_root))
        results.append({
            "id": f"{rel_path}::chunk_{idx}",
            "text": chunk,
            "file_path": rel_path,
            "start_line": start_line,
            "end_line": end_line,
        })

    return results


def ingest_repo(repo_path_str: str):
    repo_path = Path(repo_path_str).resolve()
    if not repo_path.exists() or not repo_path.is_dir():
        print(f"Błąd: Folder '{repo_path}' nie istnieje.")
        sys.exit(1)

    if CHROMA_PATH.exists():
        shutil.rmtree(CHROMA_PATH)

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.create_collection(name=COLLECTION_NAME)

    files = get_code_files(repo_path)
    print(f"Znaleziono {len(files)} plików z kodem w: {repo_path}")

    all_chunks = []
    for f in files:
        all_chunks.extend(split_file_with_lines(f, repo_path))

    print(f"Pocięto na {len(all_chunks)} fragmentów. Generuję embeddingi...")

    for i, item in enumerate(all_chunks, start=1):
        response = ollama.embed(model=EMBED_MODEL, input=item["text"])
        embedding = response["embeddings"][0]

        collection.add(
            ids=[item["id"]],
            embeddings=[embedding],
            documents=[item["text"]],
            metadatas=[{
                "file_path": item["file_path"],
                "start_line": item["start_line"],
                "end_line": item["end_line"],
            }],
        )

        if i % 10 == 0 or i == len(all_chunks):
            print(f"Przetworzono {i}/{len(all_chunks)} fragmentów...")

    print("Gotowe! Baza zapisana w ./chroma_db")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Użycie: python src/ingest.py /sciezka/do/twojego/repo")
        sys.exit(1)
    ingest_repo(sys.argv[1])