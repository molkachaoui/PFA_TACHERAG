import json
import os
from typing import List, Dict, Tuple
import numpy as np
from .embedder import EdgeEmbedder
from .vector_store import VectorStore


class EdgeHistoryIndexer:
    """
    Builds searchable FAISS index from edges' historical data (expertise & performance).
    
    Pipeline:
    1. Load edge data from edges_collected_data.json
    2. Create historical data chunk per edge (expertise + performance combined)
    3. Generate embeddings for each chunk
    4. Build FAISS index and save to disk
    
    The index enables semantic similarity search between task descriptions
    and what edges have historically been good at (expertise and performance).
    """
    
    def __init__(self, embedder: EdgeEmbedder, vector_store: VectorStore):
        """
        Initialize indexer with embedder and vector store.
        
        Args:
            embedder: EdgeEmbedder instance for text→vector conversion
            vector_store: VectorStore instance for FAISS storage
        """
        self.embedder = embedder
        self.vector_store = vector_store
        self.edge_data = None
        self.chunks = []  # List of (text, metadata) tuples
        self.embeddings = None  # (N, 384) array
        
        print("✓ EdgeHistoryIndexer initialized")
    
    def load_edge_data(self) -> List[Dict]:
        """
        Load edges_collected_data.json from disk.
        
        Returns:
            List of edge dictionaries with all metadata
            
        Raises:
            FileNotFoundError: If edges_collected_data.json not found
        """
        data_path = "data/edges_collected_data.json"
        
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Edge data file not found: {data_path}")
        
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.edge_data = data.get('edges', [])
        print(f"✓ Loaded {len(self.edge_data)} edges from {data_path}")
        
        return self.edge_data
    
    def create_text_chunks(self, edge: Dict) -> List[Tuple[str, Dict]]:
        """
        Create 1 text chunk from a single edge based on HISTORICAL DATA ONLY.
        
        Chunk:
        - Historical Data: Edge's expertise areas and performance history with task success rates
          (Focuses on what the edge has successfully done in the past)
        
        Similarity matching is based ONLY on:
        1. Task description vs. edge expertise (what tasks can it handle)
        2. Task description vs. edge performance history (what it has completed)
        
        Resources are NOT used for semantic similarity (handled separately).
        
        Args:
            edge: Single edge dictionary from edges_collected_data.json
        
        Returns:
            List of (text, metadata) tuples with single historical chunk
            Example:
                [
                    ("E5 at HPC_Center has expertise in... and has completed...", 
                     {"edge_id": "E5", "chunk_type": "historical", ...}),
                ]
        """
        edge_id = edge.get('edge_id', 'Unknown')
        location = edge.get('location', 'Unknown')
        performance = edge.get('performance', {})
        expertise = edge.get('expertise', {})
        
        chunks = []
        
        # COMBINED CHUNK: Historical Edge Data (Expertise + Performance)
        # This is what gets matched against task descriptions
        
        # Build expertise part
        expertise_parts = []
        if expertise:
            expertise_parts.append(f"{edge_id} specializes in: ")
            expertise_tasks = []
            
            for task, score_data in expertise.items():
                # Handle both formats:
                # 1. Direct float: "video_processing": 0.92
                # 2. Dict with success_rate: "video_processing": {"success_rate": 0.92, ...}
                if isinstance(score_data, dict):
                    score = score_data.get('success_rate', 0.0)
                else:
                    score = score_data
                
                expertise_tasks.append(f"{task} ({float(score):.0f}% success)")
            
            expertise_parts.append(", ".join(expertise_tasks))
        else:
            expertise_parts.append(f"{edge_id} is a general-purpose edge node with basic capabilities")
        
        # Build performance part
        performance_parts = []
        total_tasks = performance.get('total_tasks', 0)
        success_rate = performance.get('success_rate', 0.0)
        avg_time = performance.get('avg_completion_time', 0.0)
        completed = performance.get('completed', 0)
        failed = performance.get('failed', 0)
        
        performance_parts.append(
            f"{edge_id} has completed {completed} tasks with {success_rate:.1f}% success rate, "
            f"average completion time {avg_time:.1f}s, and {failed} failures"
        )
        
        # Combine expertise and performance into single historical chunk
        historical_text = ". ".join(expertise_parts) + ". " + performance_parts[0]
        
        chunks.append((
            historical_text,
            {
                "edge_id": edge_id,
                "chunk_type": "historical",
                "location": location,
                "expertise_count": len(expertise),
                "success_rate": success_rate,
                "avg_completion_time": avg_time,
                "total_tasks": total_tasks,
                "completed_tasks": completed,
                "failed_tasks": failed
            }
        ))
        
        return chunks
    
    def generate_embeddings(self, chunks: List[Tuple[str, Dict]]) -> Tuple[np.ndarray, List[Dict]]:
        """
        Generate embeddings for all chunks using the embedder.
        
        Args:
            chunks: List of (text, metadata) tuples
        
        Returns:
            (embeddings, metadata_list) tuple where:
            - embeddings: (N, 384) numpy array
            - metadata_list: List of metadata dicts corresponding to rows
        """
        texts = [text for text, _ in chunks]
        metadata_list = [meta for _, meta in chunks]
        
        # Batch embed all texts at once
        embeddings = self.embedder.embed_batch(texts)
        
        print(f"✓ Generated embeddings for {len(texts)} chunks")
        print(f"  Shape: {embeddings.shape}")
        
        return embeddings, metadata_list
    
    def build_index(self, embeddings: np.ndarray, metadata_list: List[Dict]):
        """
        Build FAISS index and save to disk.
        
        Args:
            embeddings: (N, 384) numpy array of embeddings
            metadata_list: Corresponding metadata for each embedding
        """
        # Add vectors to FAISS index
        self.vector_store.add_vectors(embeddings, metadata_list)
        
        # Save index to disk
        self.vector_store.save_to_disk()
        
        print(f"✓ Built and saved FAISS index with {len(metadata_list)} vectors")
    
    def index_all_edges(self):
        """
        Main orchestration method: Build complete index from edges data.
        
        Pipeline:
        1. Load edges_collected_data.json
        2. Create 1 historical data chunk per edge (expertise + performance)
        3. Generate embeddings for all chunks
        4. Build FAISS index
        5. Save to data/vector_store/
        
        The index enables semantic similarity search between task descriptions
        and historical edge capabilities (expertise & performance).
        
        Returns:
            bool: True if successful
        """
        print("\n" + "="*60)
        print("STARTING EDGE INDEX CREATION")
        print("="*60)
        
        # Step 1: Load data
        edges = self.load_edge_data()
        
        # Step 2: Create chunks for all edges
        print(f"\nCreating text chunks...")
        all_chunks = []
        for edge in edges:
            edge_chunks = self.create_text_chunks(edge)
            all_chunks.extend(edge_chunks)
        
        print(f"✓ Created {len(all_chunks)} chunks from {len(edges)} edges")
        self.chunks = all_chunks
        
        # Step 3: Generate embeddings
        print(f"\nGenerating embeddings...")
        embeddings, metadata_list = self.generate_embeddings(all_chunks)
        self.embeddings = embeddings
        
        # Step 4: Build and save index
        print(f"\nBuilding FAISS index...")
        self.build_index(embeddings, metadata_list)
        
        print("\n" + "="*60)
        print("✓ INDEX CREATION COMPLETE")
        print("="*60)
        print(f"Total vectors: {len(metadata_list)}")
        print(f"Embedding dimension: 384")
        print(f"Saved to: data/vector_store/")
        
        return True
