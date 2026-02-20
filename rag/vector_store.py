import json
import os
from typing import List, Dict, Tuple
import numpy as np
import faiss


class VectorStore:
    """
    FAISS-based vector storage for semantic search over edge embeddings.
    
    Stores 384-dimensional embeddings and performs fast nearest-neighbor search.
    Supports metadata tracking (edge_id, chunk_type, etc.) alongside vectors.
    """
    def __init__(self, dimension: int = 384, index_type: str = "FLAT"):
        """
        Initialize FAISS vector index.
        
        Args:
            dimension: Embedding vector size (default 384 for all-MiniLM-L6-v2)
            index_type: FAISS index algorithm:
                - "FLAT": Exact L2 search (best for small datasets <100K)
                - "HNSW": Approximate search, very fast (for large datasets)
                - "IVF": Inverted file search, memory efficient
        
        The index is stored in memory initially, then saved to disk in add_vectors().
        """
        self.dimension = dimension
        self.index_type = index_type
        self.vector_count = 0
        self.metadata_store = {}  # Map: vector_id → metadata dict
        self.id_counter = 0  # Track next available ID
        
        # Create FAISS index based on type
        if index_type.upper() == "HNSW":
            # HNSW: Fast approximate search
            self.index = faiss.IndexHNSWFlat(dimension, 32)  # 32 = M parameter
            self.index.hnsw.efConstruction = 200
        elif index_type.upper() == "IVF":
            # IVF: Inverted file index (needs training on data)
            quantizer = faiss.IndexFlatL2(dimension)
            nlist = 100  # Number of clusters
            self.index = faiss.IndexIVFFlat(quantizer, dimension, nlist)
            self.trained = False
        else:
            # Default: FLAT - Exact L2 search (best for small datasets)
            self.index = faiss.IndexFlatL2(dimension)
        
        # Make index CPU-based (can be GPU with GPU_RESOURCES)
        self.index_type_actual = index_type.upper()
        
        print(f"✓ VectorStore initialized")
        print(f"  Index type: {self.index_type_actual}")
        print(f"  Dimension: {dimension}")
        print(f"  Storage path: data/vector_store/")
    
    def add_vectors(self, embeddings: np.ndarray, metadatas: List[Dict]) -> List[int]:
        """
        Add embeddings to the index with associated metadata.
        
        Process:
        1. Validate embeddings shape matches dimension
        2. Convert to float32 (required by FAISS)
        3. Add vectors to index
        4. Store metadata with IDs
        5. Update counters
        
        Args:
            embeddings: (N, 384) numpy array of float32 embeddings
            metadatas: List of N metadata dictionaries
                      Example: [{"edge_id": "E5", "chunk_type": "expertise", ...}, ...]
        
        Returns:
            List of vector IDs assigned to the embeddings (sequential from 0)
            
        Example:
            >>> embeddings = np.random.randn(10, 384).astype(np.float32)
            >>> metadatas = [{"edge_id": "E1", "chunk_type": "expertise"}, ...]
            >>> ids = vector_store.add_vectors(embeddings, metadatas)
            >>> ids
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        """
        # Validate inputs
        if embeddings.shape[0] != len(metadatas):
            raise ValueError(
                f"Embeddings count ({embeddings.shape[0]}) != "
                f"Metadata count ({len(metadatas)})"
            )
        
        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension ({embeddings.shape[1]}) != "
                f"Index dimension ({self.dimension})"
            )
        
        # Convert to float32 (required by FAISS)
        embeddings = embeddings.astype(np.float32)
        
        # Train index if needed (for IVF indexes)
        if self.index_type_actual == "IVF" and not hasattr(self, 'trained'):
            if embeddings.shape[0] >= 1000:
                # IVF needs training on sample data
                self.index.train(embeddings)
                self.trained = True
        
        # Add vectors to index
        start_id = self.id_counter
        self.index.add(embeddings)
        self.vector_count += len(embeddings)
        
        # Store metadata with sequential IDs
        assigned_ids = []
        for i, metadata in enumerate(metadatas):
            vector_id = start_id + i
            metadata['vector_id'] = vector_id
            self.metadata_store[vector_id] = metadata
            assigned_ids.append(vector_id)
        
        self.id_counter = start_id + len(metadatas)
        
        print(f"✓ Added {len(embeddings)} vectors to index")
        print(f"  Total vectors: {self.vector_count}")
        print(f"  Next ID: {self.id_counter}")
        
        return assigned_ids
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[float, Dict, np.ndarray]]:
        """
        Find K nearest neighbors to query embedding using FAISS index.
        
        Process:
        1. Validate query embedding
        2. Convert to float32
        3. Search index (L2 distance)
        4. Retrieve top-K nearest vectors
        5. Fetch corresponding metadata
        6. Return sorted by relevance
        
        Args:
            query_embedding: (384,) vector to search for
            top_k: Number of results to return (default 5)
        
        Returns:
            List of (distance, metadata, embedding) tuples, sorted by distance (ascending)
            - distance: L2 distance (lower = more similar)
            - metadata: Dict with edge_id, chunk_type, and other info
            - embedding: The actual stored vector
            
        Example:
            >>> query = embedder.embed_text("Find GPU processing edges")
            >>> results = vector_store.search(query, top_k=5)
            >>> for distance, meta, vec in results:
            ...     print(f"{meta['edge_id']}: {distance:.4f}")
        """
        # Validate and prepare query
        if len(query_embedding.shape) != 1:
            raise ValueError(f"Query must be 1D array, got shape {query_embedding.shape}")
        
        if query_embedding.shape[0] != self.dimension:
            raise ValueError(
                f"Query dimension ({query_embedding.shape[0]}) != "
                f"Index dimension ({self.dimension})"
            )
        
        # Check we have vectors
        if self.vector_count == 0:
            return []
        
        # Adjust top_k if needed
        k = min(top_k, self.vector_count)
        
        # Convert to float32 and reshape for FAISS
        query_embedding = query_embedding.astype(np.float32).reshape(1, -1)
        
        # Search FAISS index
        distances, indices = self.index.search(query_embedding, k)
        
        # Extract distances and indices from batch query
        distances = distances[0]
        indices = indices[0]
        
        # Build results with metadata
        results = []
        for distance, idx in zip(distances, indices):
            if idx < 0:  # Invalid index marker
                continue
            
            metadata = self.metadata_store.get(idx, {})
            
            # Retrieve original embedding (optional, for debugging)
            # For efficiency, we don't store embeddings unless needed
            embedding = None  # Could reconstruct if needed
            
            # Convert L2 distance to similarity (higher = more relevant)
            similarity = 1.0 / (1.0 + distance)  # Normalized similarity score
            
            results.append((distance, metadata, embedding))
        
        return results
    
    def save_to_disk(self, base_path: str = "data/vector_store"):
        """
        Persist FAISS index and metadata to disk.
        
        Saves two files:
        1. index.faiss: Binary FAISS index structure
        2. metadata.json: JSON file with metadata for each vector
        
        Args:
            base_path: Directory to save files (default: data/vector_store)
            
        Example:
            >>> vector_store.save_to_disk()
            >>> # Creates: data/vector_store/index.faiss
            >>>           data/vector_store/metadata.json
        """
        # Create directory if needed
        os.makedirs(base_path, exist_ok=True)
        
        # Save FAISS index
        index_path = os.path.join(base_path, "index.faiss")
        faiss.write_index(self.index, index_path)
        print(f"✓ Saved FAISS index to {index_path}")
        
        # Save metadata as JSON
        metadata_path = os.path.join(base_path, "metadata.json")
        # Convert int keys to strings for JSON compatibility
        metadata_json = {str(k): v for k, v in self.metadata_store.items()}
        
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump({
                "vector_count": self.vector_count,
                "dimension": self.dimension,
                "index_type": self.index_type_actual,
                "metadata_store": metadata_json
            }, f, indent=2)
        
        print(f"✓ Saved metadata to {metadata_path}")
    
    def load_from_disk(self, base_path: str = "data/vector_store"):
        """
        Load FAISS index and metadata from disk.
        
        Reads previously saved index and metadata files.
        
        Args:
            base_path: Directory containing index files (default: data/vector_store)
            
        Returns:
            bool: True if loaded successfully
            
        Raises:
            FileNotFoundError: If index or metadata files not found
            
        Example:
            >>> vector_store = VectorStore()
            >>> vector_store.load_from_disk()
            >>> # Ready to search
        """
        index_path = os.path.join(base_path, "index.faiss")
        metadata_path = os.path.join(base_path, "metadata.json")
        
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Index file not found: {index_path}")
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        print(f"✓ Loaded FAISS index from {index_path}")
        
        # Load metadata
        with open(metadata_path, 'r', encoding='utf-8-sig') as f:
            data = json.load(f)
        
        self.vector_count = data.get('vector_count', 0)
        self.dimension = data.get('dimension', 384)
        self.index_type_actual = data.get('index_type', 'FLAT')
        
        # Restore metadata store (convert string keys back to ints)
        metadata_json = data.get('metadata_store', {})
        self.metadata_store = {int(k): v for k, v in metadata_json.items()}
        self.id_counter = max(self.metadata_store.keys()) + 1 if self.metadata_store else 0
        
        print(f"✓ Loaded metadata for {self.vector_count} vectors")
        print(f"  Index type: {self.index_type_actual}")
        print(f"  Dimension: {self.dimension}")
        
        return True
    
    def get_vector_count(self) -> int:
        """Return number of vectors in index."""
        return self.vector_count
    
    def get_metadata(self, vector_id: int) -> Dict:
        """Get metadata for a specific vector by ID."""
        return self.metadata_store.get(vector_id, {})
