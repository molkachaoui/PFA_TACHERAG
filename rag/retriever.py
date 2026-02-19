from typing import List, Dict, Tuple, Optional
import numpy as np
import json
import os
from .embedder import EdgeEmbedder
from .vector_store import VectorStore


class SemanticRetriever:
    """
    Semantic similarity search based on task description vs. edge historical data.
    
    Matches task descriptions with edges based on:
    1. Semantic similarity (task description vs edge expertise & performance history)
    
    Resource constraints are handled separately - NOT used for semantic similarity.
    
    Typical usage: hybrid_search(task, filters) → ranked list of eligible edges
    """
    
    def __init__(self, embedder: EdgeEmbedder, vector_store: VectorStore):
        """
        Initialize retriever with embedder and vector store.
        
        Args:
            embedder: EdgeEmbedder instance for text→vector conversion
            vector_store: VectorStore instance with loaded FAISS index
        """
        self.embedder = embedder
        self.vector_store = vector_store
        
        print("✓ SemanticRetriever initialized")
    
    def _build_task_query(self, task: Dict) -> str:
        """
        Create searchable text from task attributes for semantic similarity.
        
        Focuses ONLY on task description and category (what the task is about).
        Resources are NOT included because similarity matching is based on
        historical edge capabilities, not resource specifications.
        
        Args:
            task: Task dictionary with keys:
                  - task_id: Unique identifier
                  - category: Task type (e.g., "video_processing", "data_analysis")
                  - description: Task details
                  - priority: Priority level (HIGH/MEDIUM/LOW)
                  - requirements: Dict with resource needs (NOT used for similarity)
        
        Returns:
            Concatenated query text for embedding
            
        Example:
            >>> task = {
            ...     "task_id": "T123",
            ...     "category": "video_transcoding",
            ...     "description": "Transcode 4K video to H.264",
            ...     "priority": "HIGH",
            ...     "requirements": {"cpu_cores": 4, "ram_gb": 8}
            ... }
            >>> query = retriever._build_task_query(task)
            >>> print(query)
            "Task video_transcoding: Transcode 4K video to H.264. Priority: HIGH"
        """
        category = task.get('category', 'general')
        description = task.get('description', '')
        priority = task.get('priority', 'MEDIUM')
        
        # Build query text: ONLY task category, description, and priority
        # Resource requirements are NOT part of semantic similarity
        query_parts = [f"Task category: {category}"]
        
        if description:
            query_parts.append(f"Description: {description}")
        
        query_parts.append(f"Priority: {priority}")
        
        query_text = " ".join(query_parts)
        return query_text
    
    def retrieve_for_task(self, task: Dict, top_k: int = 5) -> List[Dict]:
        """
        Retrieve relevant edges for a task using semantic similarity.
        
        Semantic similarity is based ONLY on:
        - Task description & category vs. Edge historical expertise & performance
        
        Process:
        1. Create searchable query from task description and category
        2. Generate embedding for query (384 dims)
        3. Search FAISS index (find N nearest historical edge embeddings)
        4. Group by edge_id (only 1 chunk per edge now)
        5. Return ranked edges with relevance scores
        
        Note: Resource matching is handled separately (not part of semantic similarity).
        
        Args:
            task: Task dictionary with category, description, priority
            top_k: Number of unique edges to retrieve (default 5)
        
        Returns:
            List of Dict with structure:
            {
                "edge_id": "E5",
                "relevance_score": 0.87,  # Similarity of task to edge's historical capabilities
                "matched_chunks": [
                    {
                        "text": "E5 specializes in... and has completed...",
                        "chunk_type": "historical",
                        "distance": 0.15
                    }
                ],
                "metadata": {
                    "location": "HPC_Center_Sfax",
                    "success_rate": 0.95,
                    "total_tasks": 150
                }
            }
        
        Example:
            >>> task = {"task_id": "T1", "category": "video_transcoding", 
            ...         "description": "Transcode 4K video", "priority": "HIGH"}
            >>> results = retriever.retrieve_for_task(task, top_k=5)
            >>> for result in results:
            ...     print(f"{result['edge_id']}: {result['relevance_score']:.2f}")
        """
        # Step 1: Build query text
        query_text = self._build_task_query(task)
        
        # Step 2: Embed task query
        query_embedding = self.embedder.embed_text(query_text)
        
        # Step 3: Search FAISS (get top-20 chunks, more than top_k*3 for aggregation)
        search_k = min(top_k * 3, 20)
        raw_results = self.vector_store.search(query_embedding, top_k=search_k)
        
        # Step 4: Group chunks by edge_id and aggregate scores
        edge_results = {}  # edge_id → {chunks: [], distances: []}
        
        for distance, metadata, _ in raw_results:
            if not metadata or 'edge_id' not in metadata:
                continue
            
            edge_id = metadata['edge_id']
            
            if edge_id not in edge_results:
                edge_results[edge_id] = {
                    'chunks': [],
                    'distances': [],
                    'metadata': metadata
                }
            
            # Convert L2 distance to similarity score (0-1)
            similarity = 1.0 / (1.0 + distance)
            
            edge_results[edge_id]['chunks'].append(metadata)
            edge_results[edge_id]['distances'].append(similarity)
        
        # Step 5: Calculate average relevance per edge and prepare output
        final_results = []
        
        for edge_id, data in edge_results.items():
            avg_relevance = np.mean(data['distances'])
            
            result = {
                "edge_id": edge_id,
                "relevance_score": float(avg_relevance),
                "matched_chunks": data['chunks'],
                "metadata": self.vector_store.get_metadata(data['metadata'].get('vector_id', 0))
                            or data['metadata']
            }
            final_results.append(result)
        
        # Step 6: Sort by relevance (descending) and return top-k edges
        final_results.sort(key=lambda x: x['relevance_score'], reverse=True)
        
        return final_results[:top_k]
    
    def retrieve_similar_edges(self, reference_edge_id: str, top_k: int = 5) -> List[Dict]:
        """
        Find edges similar to a reference edge.
        
        Useful for: load balancing, finding backup nodes, workload distribution.
        
        Process:
        1. Get all chunks for reference edge from metadata
        2. Average their embeddings
        3. Search for similar chunks in index
        4. Return most similar edges (excluding reference)
        
        Args:
            reference_edge_id: Edge ID to find similar edges for
            top_k: Number of similar edges to return
        
        Returns:
            List of similar edges with relevance scores (reference edge excluded)
        """
        # Get all chunks for reference edge
        reference_chunks = []
        
        for vector_id, metadata in self.vector_store.metadata_store.items():
            if metadata.get('edge_id') == reference_edge_id:
                reference_chunks.append(metadata)
        
        if not reference_chunks:
            print(f"⚠ No chunks found for edge {reference_edge_id}")
            return []
        
        # Build query from reference edge info
        query_text = f"Similar to edge {reference_edge_id}"
        if reference_chunks:
            expertise = reference_chunks[0].get('expertise_count', 0)
            success_rate = reference_chunks[0].get('success_rate', 0)
            
            query_text += f" with {expertise} expertise areas and {success_rate:.0f}% success"
        
        # Embed and search
        query_embedding = self.embedder.embed_text(query_text)
        raw_results = self.vector_store.search(query_embedding, top_k=top_k * 2)
        
        # Aggregate and filter (exclude reference edge)
        edge_results = {}
        
        for distance, metadata, _ in raw_results:
            if not metadata:
                continue
            
            edge_id = metadata['edge_id']
            
            # Skip reference edge itself
            if edge_id == reference_edge_id:
                continue
            
            if edge_id not in edge_results:
                edge_results[edge_id] = {'distances': [], 'metadata': metadata}
            
            similarity = 1.0 / (1.0 + distance)
            edge_results[edge_id]['distances'].append(similarity)
        
        # Prepare results
        final_results = []
        for edge_id, data in edge_results.items():
            avg_relevance = np.mean(data['distances'])
            result = {
                "edge_id": edge_id,
                "relevance_score": float(avg_relevance),
                "reason": "Similar expertise and performance profile"
            }
            final_results.append(result)
        
        final_results.sort(key=lambda x: x['relevance_score'], reverse=True)
        return final_results[:top_k]
    
    def hybrid_search(
        self, 
        task: Dict, 
        filters: Optional[Dict] = None,
        top_k: int = 5,
        eligible_edge_ids: Optional[List[str]] = None
    ) -> List[Dict]:
        """
        Hybrid search: Semantic similarity based on historical edge data.
        
        KEY: Similarity is based ONLY on task description vs. edge historical capabilities
        (expertise + performance). Resources are NOT part of semantic matching.
        
        Process:
        1. Build semantic query from task description
        2. Search FAISS index (find similar historical edge chunks)
        3. FILTER to only eligible_edge_ids (from geographic prefiltering)
        4. Get unique edges from filtered semantic results
        5. Load full edge data from edges_collected_data.json for resource info
        6. Rank by relevance score
        7. Return top-K edges with full context
        
        Args:
            task: Task dict with category, description, requirements
            filters: Optional constraints dict (for logging only):
                {
                    "min_cpu_available": 4,
                    "min_ram_available": 8,
                    "only_status": "active"
                }
            top_k: Number of results to return (default 5)
            eligible_edge_ids: List of edge IDs to CONSTRAIN search to (from geographic prefilter)
                              If None, searches all edges (backward compatible)
        
        Returns:
            List of edges sorted by semantic relevance (only from eligible_edge_ids)
        """
        # Default filters if not provided
        if filters is None:
            filters = {}
        
        print(f"  🔍 Hybrid Search (Constrained to Prefiltered Edges):")
        if eligible_edge_ids:
            print(f"     • Search scope: ONLY {len(eligible_edge_ids)} prefiltered edges ({eligible_edge_ids})")
        else:
            print(f"     • Search scope: ALL edges (no geographic prefilter applied)")
        print(f"     • Task: {task.get('category', 'unknown')} - {task.get('description', 'N/A')[:60]}")
        
        # Step 1: Semantic search (get candidates)
        semantic_results = self.retrieve_for_task(task, top_k=20)
        
        if not semantic_results:
            print("     ⚠️ No results from semantic search")
            return []
        
        print(f"     ✓ Semantic search returned {len(semantic_results)} candidates from INDEX")
        
        # Step 1.5: FILTER to eligible edges (CRITICAL CHANGE)
        if eligible_edge_ids:
            semantic_results = [r for r in semantic_results if r['edge_id'] in eligible_edge_ids]
            print(f"     ✓ After geographic prefilter → {len(semantic_results)} candidates remain")
            
            if not semantic_results:
                print("     ⚠️ No results match prefiltered edges! Geographic prefilter too strict.")
                return []
        
        # Step 2: Deduplicate edges and aggregate chunks
        edge_aggregates = {}
        
        for result in semantic_results:
            edge_id = result['edge_id']
            
            if edge_id not in edge_aggregates:
                edge_aggregates[edge_id] = {
                    'relevance_scores': [],
                    'matched_chunks': [],
                    'chunk_types': set()
                }
            
            edge_aggregates[edge_id]['relevance_scores'].append(result['relevance_score'])
            
            # matched_chunks contains metadata, extract chunk_type
            for chunk_meta in result.get('matched_chunks', []):
                chunk_type = chunk_meta.get('chunk_type', 'unknown')
                edge_aggregates[edge_id]['matched_chunks'].append({
                    'chunk_type': chunk_type,
                    'metadata': chunk_meta
                })
                edge_aggregates[edge_id]['chunk_types'].add(chunk_type)
        
        print(f"     ✓ Found {len(edge_aggregates)} unique edges")
        
        # Step 3: Load full edge specs from data (for resource info)
        try:
            with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'edges_collected_data.json'), 'r') as f:
                all_edges_data = json.load(f).get('edges', [])
                edges_specs = {e['edge_id']: e for e in all_edges_data}
        except Exception as e:
            print(f"     ⚠️ Could not load edge specs: {e}")
            edges_specs = {}
        
        # Step 4: Build final results (NO HARD FILTERING - semantic ranking decides)
        filtered_results = []
        
        for edge_id, agg_data in edge_aggregates.items():
            # Average relevance across all chunks for this edge
            avg_relevance = np.mean(agg_data['relevance_scores'])
            
            # Get edge specs if available
            edge_specs = edges_specs.get(edge_id, {})
            specs = edge_specs.get('specs', {})
            performance = edge_specs.get('performance', {})
            expertise = edge_specs.get('expertise', {})
            
            cpu_cores = specs.get('cpu_cores', 0)
            ram_gb = specs.get('ram_gb', 0)
            bandwidth_mbps = specs.get('bandwidth_mbps', 0)
            
            # Try to get current load from latest update (assume fresh data)
            # Can be enhanced later with real-time load data
            cpu_pct = 10  # Default assumption: 10% utilization
            ram_pct = 15
            bandwidth_pct = 5
            
            cpu_available = cpu_cores * (1 - cpu_pct / 100) if cpu_cores > 0 else 0
            ram_available = ram_gb * (1 - ram_pct / 100) if ram_gb > 0 else 0
            bandwidth_available = bandwidth_mbps * (1 - bandwidth_pct / 100) if bandwidth_mbps > 0 else 0
            
            # Determine primary expertise match from task
            task_category = task.get('category', 'unknown')
            expertise_match = 'general'
            success_rate = 50  # Default to 50%
            
            if task_category in expertise:
                expertise_match = task_category
                exp_data = expertise[task_category]
                if isinstance(exp_data, dict):
                    success_rate = exp_data.get('success_rate', 50)
                else:
                    success_rate = exp_data
            elif expertise:
                # No direct match, average all expertise areas (same as llm_client)
                rates = []
                for cat in expertise.values():
                    if isinstance(cat, dict):
                        rate = cat.get('success_rate', 50)
                        if 0 <= rate <= 100:  # Ensure valid percentage
                            rates.append(rate)
                success_rate = (sum(rates) / len(rates)) if rates else 50
            
            result = {
                "edge_id": edge_id,
                "relevance_score": float(avg_relevance),
                "expertise_match": expertise_match,
                "success_rate": float(success_rate) if success_rate else 50,
                "available_cpu_cores": cpu_available,
                "available_ram_gb": ram_available,
                "available_bandwidth_mbps": bandwidth_available,
                "matched_chunks": agg_data['matched_chunks'],
                "chunk_types_found": list(agg_data['chunk_types'])
            }
            
            filtered_results.append(result)
        
        # Step 5: Sort by relevance and return top-k
        filtered_results.sort(key=lambda x: x['relevance_score'], reverse=True)
        
        # Step 6: Print detailed results
        print(f"\n  ✨ Semantic Search Results (Top-{min(top_k, len(filtered_results))}):")
        for i, result in enumerate(filtered_results[:top_k], 1):
            print(f"     {i}. {result['edge_id']}: {result['relevance_score']:.1%} match")
            print(f"        └─ Expertise: {result['expertise_match']} ({result['success_rate']:.0f}% success)")
            print(f"        └─ Resources: {result['available_cpu_cores']:.1f} CPU, {result['available_ram_gb']:.1f}GB RAM")
            if result['matched_chunks']:
                print(f"        └─ Matched chunks: {[c['chunk_type'] for c in result['matched_chunks']]}")
        
        return filtered_results[:top_k]
