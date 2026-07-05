import os
import sys
import subprocess

def auto_use_venv():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    venv_dir = os.path.join(script_dir, ".venv")
    if not os.path.exists(venv_dir):
        return

    real_prefix = os.path.normcase(os.path.normpath(sys.prefix))
    real_venv = os.path.normcase(os.path.normpath(venv_dir))
    
    if real_prefix != real_venv:
        if sys.platform == "win32":
            venv_python = os.path.join(venv_dir, "Scripts", "python.exe")
        else:
            venv_python = os.path.join(venv_dir, "bin", "python")
            
        if os.path.exists(venv_python):
            sys.exit(subprocess.call([venv_python] + sys.argv))

auto_use_venv()

import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HUGGINGFACE_HUB_VERBOSITY"] = "error"
os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import logging
import warnings
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

import chromadb
from sentence_transformers import SentenceTransformer

def main():
    db_path = "chroma_store"
    os.makedirs(db_path, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=db_path)
    collection = chroma_client.get_or_create_collection(name="resumes")

    model = SentenceTransformer("all-MiniLM-L6-v2")

    resumes_dir = "resumes"
    if not os.path.exists(resumes_dir):
        print(f"Error: {resumes_dir} directory not found.")
        return

    documents = []
    ids = []
    metadatas = []

    for filename in os.listdir(resumes_dir):
        if filename.endswith(".txt"):
            file_path = os.path.join(resumes_dir, filename)
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                
            documents.append(content)
            ids.append(filename)
            metadatas.append({"filename": filename})

    if documents:
        embeddings = model.encode(documents).tolist()
        collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

    print(f"Successfully indexed {len(documents)} resumes in ChromaDB.")

if __name__ == "__main__":
    main()
