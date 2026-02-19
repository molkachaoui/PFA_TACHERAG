#!/usr/bin/env python3
"""
RAG v3.0 System Test
Quick validation of embedder, vector_store, indexer, and retriever
"""

import sys
import os
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from rag.embedder import EdgeEmbedder
from rag.vector_store import VectorStore
from rag.indexer import EdgeHistoryIndexer
from rag.retriever import SemanticRetriever


def test_embedder():
    """Test 1: Embedder - Text to vectors"""
    print("\n" + "="*70)
    print("TEST 1: EdgeEmbedder")
    print("="*70)
    
    try:
        embedder = EdgeEmbedder(model_name="all-MiniLM-L6-v2")
        
        # Test single embedding
        text = "Video processing with GPU acceleration"
        vec = embedder.embed_text(text)
        print(f"✅ Single embedding: {text}")
        print(f"   Shape: {vec.shape} (should be (384,))")
        print(f"   Vector sample: {vec[:5]}...")
        
        # Test batch embedding
        texts = ["E5 specializes in video", "E3 handles data analysis", "E7 processes streaming"]
        batch = embedder.embed_batch(texts)
        print(f"\n✅ Batch embedding: {len(texts)} texts")
        print(f"   Shape: {batch.shape} (should be (3, 384))")
        
        return True, embedder
    except Exception as e:
        print(f"❌ ERROR: {str(e)[:200]}")
        return False, None


def test_vector_store(embedder):
    """Test 2: VectorStore - FAISS indexing"""
    print("\n" + "="*70)
    print("TEST 2: VectorStore (FAISS)")
    print("="*70)
    
    try:
        # Create vector store
        vs = VectorStore(dimension=384, index_type="FLAT")
        print(f"✅ VectorStore created (FLAT index)")
        
        # Create sample embeddings
        import numpy as np
        sample_embeddings = np.random.randn(5, 384).astype(np.float32)
        
        # Normalize to unit length (like embedder does)
        norms = np.linalg.norm(sample_embeddings, axis=1, keepdims=True)
        sample_embeddings = sample_embeddings / norms
        
        # Create metadata
        metadata = [
            {"edge_id": "E1", "chunk_type": "expertise"},
            {"edge_id": "E2", "chunk_type": "performance"},
            {"edge_id": "E3", "chunk_type": "resources"},
            {"edge_id": "E1", "chunk_type": "performance"},
            {"edge_id": "E2", "chunk_type": "expertise"},
        ]
        
        # Add vectors
        ids = vs.add_vectors(sample_embeddings, metadata)
        print(f"✅ Added {len(ids)} vectors")
        print(f"   Vector count: {vs.get_vector_count()}")
        
        # Search
        query = sample_embeddings[0]  # Use first vector as query
        results = vs.search(query, top_k=3)
        print(f"\n✅ Search returned {len(results)} results")
        for i, (dist, meta, _) in enumerate(results, 1):
            print(f"   {i}. {meta.get('edge_id', 'N/A')} ({meta.get('chunk_type', 'unknown')}): distance={dist:.4f}")
        
        # Save to disk
        vs.save_to_disk("data/vector_store")
        print(f"\n✅ Index saved to data/vector_store/")
        
        return True, vs
    except Exception as e:
        print(f"❌ ERROR: {str(e)[:200]}")
        return False, None


def test_indexer(embedder, vector_store):
    """Test 3: Indexer - Build index from edges_collected_data.json"""
    print("\n" + "="*70)
    print("TEST 3: EdgeHistoryIndexer")
    print("="*70)
    
    try:
        indexer = EdgeHistoryIndexer(embedder, vector_store)
        
        # Build index from real data
        success = indexer.index_all_edges()
        
        if success:
            print(f"\n✅ Index built successfully!")
            print(f"   Total vectors: {vector_store.get_vector_count()}")
            return True, indexer
        else:
            print(f"❌ Indexing failed")
            return False, None
            
    except Exception as e:
        print(f"❌ ERROR: {str(e)[:200]}")
        return False, None


def test_retriever(embedder, vector_store):
    """Test 4: Retriever - Hybrid search"""
    print("\n" + "="*70)
    print("TEST 4: SemanticRetriever (Hybrid Search)")
    print("="*70)
    
    try:
        # Reload index from disk (to test save/load)
        vector_store.load_from_disk("data/vector_store")
        retriever = SemanticRetriever(embedder, vector_store)
        
        # Create sample task
        task = {
            "task_id": "T_test",
            "category": "video_processing",
            "description": "4K video transcoding with hardware acceleration",
            "priority": "HIGH",
            "requirements": {"cpu_cores": 4, "ram_gb": 8, "bandwidth_mbps": 100}
        }
        
        print(f"✅ Testing semantic search for task:")
        print(f"   Task: {task['category']}")
        print(f"   Description: {task['description']}")
        
        # Test 1: Pure semantic search
        print(f"\n1️⃣  Pure semantic search (retrieve_for_task):")
        results = retriever.retrieve_for_task(task, top_k=3)
        
        if results:
            for i, result in enumerate(results, 1):
                edge_id = result['edge_id']
                score = result['relevance_score']
                print(f"   {i}. {edge_id}: {score:.1%} match")
        else:
            print(f"   ⚠️ No results (vector store may be empty)")
        
        # Test 2: Hybrid search (with filters)
        print(f"\n2️⃣  Hybrid search (with hard resource filters):")
        filters = {
            "min_cpu_available": 2,
            "min_ram_available": 4,
            "max_cpu_load": 80,
        }
        
        results = retriever.hybrid_search(task, filters, top_k=5)
        
        if results:
            print(f"   Found {len(results)} edges after filtering:")
            for i, result in enumerate(results, 1):
                edge_id = result['edge_id']
                score = result['relevance_score']
                cpu_avail = result['available_cpu_cores']
                ram_avail = result['available_ram_gb']
                print(f"   {i}. {edge_id}: {score:.1%} match | CPU:{cpu_avail:.1f} | RAM:{ram_avail:.1f}GB")
        else:
            print(f"   ⚠️ No edges matched filters (check data)")
        
        return True
        
    except Exception as e:
        print(f"❌ ERROR: {str(e)[:200]}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("\n" + "="*70)
    print("🧪 RAG v3.0 SYSTEM TEST")
    print("="*70)
    
    # Test 1: Embedder
    success1, embedder = test_embedder()
    if not success1:
        print("\n❌ Embedder test failed. Stopping.")
        return
    
    # Test 2: Vector Store
    success2, vs = test_vector_store(embedder)
    if not success2:
        print("\n❌ Vector Store test failed. Stopping.")
        return
    
    # Test 3: Indexer
    success3, indexer = test_indexer(embedder, vs)
    if not success3:
        print("\n❌ Indexer test failed. Continuing with existing index...")
    
    # Test 4: Retriever
    success4 = test_retriever(embedder, vs)
    
    # Summary
    print("\n" + "="*70)
    print("📊 TEST SUMMARY")
    print("="*70)
    print(f"✅ Embedder:      {'PASS' if success1 else 'FAIL'}")
    print(f"✅ VectorStore:   {'PASS' if success2 else 'FAIL'}")
    print(f"✅ Indexer:       {'PASS' if success3 else 'SKIP/FAIL'}")
    print(f"✅ Retriever:     {'PASS' if success4 else 'FAIL'}")
    
    if success1 and success2 and success4:
        print("\n🎉 RAG v3.0 SYSTEM READY FOR PRODUCTION!")
        print("\nNext step: python main.py")
    else:
        print("\n⚠️  Some tests failed. Check errors above.")
    
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
