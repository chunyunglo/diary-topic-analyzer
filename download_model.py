import os
from sentence_transformers import SentenceTransformer

def download_model():
    """
    Download the model to the default cache directory.
    This script is intended to be run during the Docker build process.
    """
    print("Downloading model for Docker build...")
    
    # Set cache directory explicitly to ensure it matches where the app looks for it
    # In Docker, we'll set HOME to /home/user, so cache will be in /home/user/.cache
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "sentence_transformers")
    os.makedirs(cache_dir, exist_ok=True)
    
    print(f"Cache directory: {cache_dir}")
    
    # Download the model
    model = SentenceTransformer(
        "paraphrase-multilingual-MiniLM-L12-v2",
        cache_folder=cache_dir,
        device='cpu'
    )
    
    print("Model downloaded successfully!")

if __name__ == "__main__":
    download_model()
