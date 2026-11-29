import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import sys
import ollama
import chromadb

from config import CHROMA_PATH, COLLECTION_NAME, EMBED_MODEL, CHAT_MODEL


def add_line_numbers(text: str, start_line: int) -> str:
    lines = text.splitlines()
    numbered = [f"{start_line + idx:4d} | {line}" for idx, line in enumerate(lines)]
    return "\n".join(numbered)


def retrieve_context(question: str, top_k: int = 5) -> str:
    if not CHROMA_PATH.exists():
        print("Brak bazy! Najpierw uruchom: python src/ingest.py /sciezka/do/repo")
        sys.exit(1)

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_collection(name=COLLECTION_NAME)

    q_embed = ollama.embed(model=EMBED_MODEL, input=question)["embeddings"][0]
    results = collection.query(query_embeddings=[q_embed], n_results=top_k)

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    context_blocks = []
    for doc, meta in zip(documents, metadatas):
        numbered_doc = add_line_numbers(doc, meta["start_line"])
        header = f"=== PLIK: {meta['file_path']} (zakres chunka: {meta['start_line']}-{meta['end_line']}) ==="
        context_blocks.append(f"{header}\n{numbered_doc}")

    return "\n\n".join(context_blocks)


def ask_codebase(question: str):
    print("Szukam w kodzie...\n")
    context = retrieve_context(question, top_k=5)

    system_prompt = (
        "Jesteś asystentem przeszukującym repozytorium kodu. "
        "Każda linia w dostarczonym kontekście ma swój dokładny numer na początku (np. '  42 | kod'). "
        "Twoim zadaniem jest odpowiedzieć zwięźle na pytanie użytkownika, a następnie ZAWSZE podać:\n"
        "1. Dokładną ścieżkę pliku i konkretny numer linii (lub wąski zakres linii) samego fragmentu, który odpowiada na pytanie.\n"
        "2. Dokładny wycinek tego kodu z pliku.\n"
        "Opieraj się wyłącznie na dostarczonym kontekście. Jeśli nie ma w nim odpowiedzi, napisz to wprost."
    )

    user_prompt = f"KONTEKST Z REPOZYTORIUM:\n{context}\n\nPYTANIE UŻYTKOWNIKA:\n{question}"

    stream = ollama.chat(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        stream=True,
    )

    for chunk in stream:
        print(chunk["message"]["content"], end="", flush=True)
    print("\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Użycie: python src/ask.py "Gdzie jest mowa o cenach korepetycji?"')
        sys.exit(1)
    ask_codebase(" ".join(sys.argv[1:]))