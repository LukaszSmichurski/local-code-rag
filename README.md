# Local Codebase RAG

Lokalny asystent do przeszukiwania repozytoriów kodu w oparciu o architekturę **RAG (Retrieval-Augmented Generation)**, działający w 100% offline z wykorzystaniem **Ollama** i **ChromaDB**.

## Jak to działa?
1. **Indeksowanie (`src/ingest.py`):** Skanuje wskazane repozytorium, dzieli pliki źródłowe z zachowaniem struktury składni (klasy, funkcje) oraz numerów linii, generuje lokalne wektory (`bge-m3`) i zapisuje je w bazie ChromaDB.
2. **Wyszukiwanie i generowanie (`src/ask.py`):** Zamienia zapytanie na wektor, pobiera najbardziej trafne fragmenty kodu, numeruje ich wiersze i przekazuje je do modelu koderskiego (`qwen2.5-coder:7b`), który odpowiada ze wskazaniem dokładnego pliku i numerów linii.

## Wymagania
* Python 3.10+
* Zainstalowana [Ollama](https://ollama.com/)

## Instalacja i uruchomienie

1. Pobierz wymagane modele w Ollamie:
```bash
ollama pull bge-m3
ollama pull qwen2.5-coder:7b