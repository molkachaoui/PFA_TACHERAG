import numpy as np
from sentence_transformers import SentenceTransformer
import torch


class EdgeEmbedder:
    """
    Converts text descriptions to 384-dimensional semantic embeddings.
    Uses sentence-transformers' all-MiniLM-L6-v2 model for efficient encoding.
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the EdgeEmbedder.
        
        Args:
            model_name: HuggingFace model identifier (default: all-MiniLM-L6-v2)
                       - 384 dimensions
                       - ~80MB size
                       - Fast inference (~10ms per text)
        
        Loads pre-trained model, initializer tokenizer, and sets device (CPU/GPU).
        """
        # Detect device: GPU if available, else CPU
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load pre-trained sentence transformer model
        self.model = SentenceTransformer(model_name, device=self.device)
        
        # Store model info
        self.model_name = model_name
        self.embedding_dim = 384  # all-MiniLM-L6-v2 output dimension
        
        print(f"✓ EdgeEmbedder initialized")
        print(f"  Model: {model_name}")
        print(f"  Dimensions: {self.embedding_dim}")
        print(f"  Device: {self.device}")
    
    def embed_text(self, text: str) -> np.ndarray:
        """
        Convert a single text string to a 384-dimensional embedding vector.
        
        Process:
        1. Tokenize: text → token IDs
        2. Neural Network: pass tokens through transformer layers
        3. Pool: aggregate token outputs into single vector
        4. Normalize: scale vector to unit length (L2 normalization)
        
        Args:
            text: String to embed (e.g., "Edge E6 with GPU and video processing expertise")
        
        Returns:
            np.ndarray: Shape (384,) - normalized embedding vector
            
        Example:
            >>> embedder = EdgeEmbedder()
            >>> vec = embedder.embed_text("GPU processing expert")
            >>> vec.shape
            (384,)
        """
        # Encode single text with normalization
        embedding = self.model.encode(text, normalize_embeddings=True)
        
        return embedding
    
    def embed_batch(self, texts: list) -> np.ndarray:
        """
        Convert a batch of text strings to embedding vectors (faster than one-by-one).
        
        Process:
        1. Batch tokenization: all texts → token IDs
        2. Batch neural network: parallel transformer inference
        3. Batch pooling: aggregate outputs
        4. Batch normalization: scale vectors to unit length
        
        Args:
            texts: List of strings to embed
                   Example: ["Edge E1 expertise", "Edge E2 resources", ...]
        
        Returns:
            np.ndarray: Shape (N, 384) - matrix of normalized embeddings
                       - N = number of texts
                       - 384 = embedding dimension
        
        Performance:
            - 100 texts: ~50-100ms (vs ~1000ms one-by-one)
            - GPU: 5-10x faster than CPU
            
        Example:
            >>> embedder = EdgeEmbedder()
            >>> texts = ["Edge E1", "Edge E2", "Edge E3"]
            >>> matrix = embedder.embed_batch(texts)
            >>> matrix.shape
            (3, 384)
        """
        # Encode batch with normalization (returns np.ndarray)
        embeddings = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        
        return embeddings
    
    def get_embedding_dim(self) -> int:
        """Return embedding vector dimension (384)."""
        return self.embedding_dim
    
    def get_device(self) -> str:
        """Return current device (cuda or cpu)."""
        return self.device
