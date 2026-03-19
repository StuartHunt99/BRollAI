# narnia_html_indexer.py
import os
from pathlib import Path
import re
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from tqdm import tqdm
import argparse

# === CONFIG ===
HTML_FOLDER = "narnia_html"               # Folder with your HTML files
DB_PATH = "./narnia_text.db"              # ChromaDB folder
EMBEDDING_MODEL = "all-MiniLM-L6-v2"      # Fast & good for semantic search
CHUNK_TARGET_WORDS = 400                  # Aim for ~ this many words per chunk
MAX_CHUNK_WORDS = 900                     # Hard cap
SHORT_DIALOGUE_THRESHOLD = 120            # chars - merge if under this and looks like dialogue

def is_likely_dialogue(text: str) -> bool:
    """Heuristic: contains quotes or common dialogue tags"""
    text = text.strip()
    return (
        '"' in text or
        any(word in text.lower() for word in ["said", "asked", "replied", "cried", "answered", "whispered"])
    )

def clean_text(text: str) -> str:
    """Clean up common HTML artifacts"""
    text = re.sub(r'\s+', ' ', text.strip())
    text = text.replace('——', '—').replace('&mdash;', '—')
    return text

def process_html_file(file_path: Path, collection, embedder):
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        soup = BeautifulSoup(f, 'html.parser')

    # Get book title from <h1> or <title>
    book_title_tag = soup.find('h1') or soup.find('title')
    book_title = book_title_tag.get_text(strip=True) if book_title_tag else file_path.stem.replace('-', ' ').title()
    book_slug = file_path.stem.lower().replace(' ', '_')

    current_chapter_num = None
    current_chapter_title = None
    current_paragraph_idx = 0

    # Find all content after contents
    body = soup.find('body')
    if not body:
        print(f"No body in {file_path}")
        return

    elements = list(body.descendants)
    in_content = False
    current_chunk_paragraphs = []
    current_chunk_text = []

    for elem in elements:
        if isinstance(elem, str):
            continue

        if elem.name == 'a' and elem.get('id', '').startswith('chap'):
            # New chapter
            if current_chunk_text:
                # Save previous chunk if any
                save_chunk(collection, embedder, book_title, book_slug,
                           current_chapter_num, current_chapter_title,
                           current_chunk_paragraphs, current_chunk_text)
                current_chunk_paragraphs = []
                current_chunk_text = []

            current_chapter_num = int(elem['id'].replace('chap', ''))
            in_content = True
            continue

        if in_content:
            if elem.name == 'h4' and current_chapter_num:
                current_chapter_title = elem.get_text(strip=True)
                continue

            if elem.name == 'p':
                text = clean_text(elem.get_text())
                if not text:
                    continue

                current_paragraph_idx += 1

                # Merge logic
                if len(current_chunk_text) == 0 or len(' '.join(current_chunk_text).split()) >= CHUNK_TARGET_WORDS:
                    # Start new chunk if empty or full
                    if current_chunk_text:
                        save_chunk(collection, embedder, book_title, book_slug,
                                   current_chapter_num, current_chapter_title,
                                   current_chunk_paragraphs, current_chunk_text)
                    current_chunk_paragraphs = [current_paragraph_idx]
                    current_chunk_text = [text]
                else:
                    # Check if short dialogue → merge
                    if len(text) < SHORT_DIALOGUE_THRESHOLD and is_likely_dialogue(text):
                        current_chunk_text.append(text)
                        current_chunk_paragraphs.append(current_paragraph_idx)
                    else:
                        # Add anyway, but check size
                        current_chunk_text.append(text)
                        current_chunk_paragraphs.append(current_paragraph_idx)

                        # If now too big, save and start new
                        if len(' '.join(current_chunk_text).split()) > MAX_CHUNK_WORDS:
                            save_chunk(collection, embedder, book_title, book_slug,
                                       current_chapter_num, current_chapter_title,
                                       current_chunk_paragraphs, current_chunk_text)
                            current_chunk_paragraphs = []
                            current_chunk_text = []

    # Save any remaining chunk
    if current_chunk_text:
        save_chunk(collection, embedder, book_title, book_slug,
                   current_chapter_num, current_chapter_title,
                   current_chunk_paragraphs, current_chunk_text)

def save_chunk(collection, embedder, book_title, book_slug, chap_num, chap_title, para_ids, texts):
    if not texts:
        return

    full_text = ' '.join(texts)
    chunk_id = f"{book_slug}_ch{chap_num if chap_num is not None else 'unknown'}_p{para_ids[0] if para_ids else '0'}-{para_ids[-1] if para_ids else '0'}"

    # Sanitize metadata — no None, no lists, no complex types
    safe_metadata = {
        "book_title": str(book_title) if book_title else "Unknown Book",
        "chapter_number": int(chap_num) if chap_num is not None else 0,
        "chapter_title": str(chap_title) if chap_title else "Untitled Chapter",
        "passage_sequence": len(texts),  # always int
        "paragraph_start": int(para_ids[0]) if para_ids else 0,
        "paragraph_end": int(para_ids[-1]) if para_ids else 0,
        "text": full_text  # long string is OK
    }

    embedding = embedder.encode(full_text).tolist()

    collection.add(
        ids=[chunk_id],
        embeddings=[embedding],
        metadatas=[safe_metadata],
        documents=[full_text]
    )

    print(f"Added chunk: {chunk_id} ({len(full_text.split())} words)")

def main(args):
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    client = chromadb.PersistentClient(path=args.db_path)
    collection = client.get_or_create_collection(
        name="narnia_text_chunks",
        metadata={"hnsw:space": "cosine"}
    )

    html_folder = Path(args.html_folder)
    html_files = list(html_folder.glob("*.html"))

    print(f"Found {len(html_files)} HTML files")
    for file_path in tqdm(html_files, desc="Processing books"):
        print(f"\nProcessing {file_path.name}")
        process_html_file(file_path, collection, embedder)

    print(f"\nDone! Collection has {collection.count()} chunks.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index Narnia HTML files into ChromaDB")
    parser.add_argument("--html-folder", default=HTML_FOLDER)
    parser.add_argument("--db-path", default=DB_PATH)
    args = parser.parse_args()
    main(args)