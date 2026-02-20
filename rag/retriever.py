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
    1. Semantic similarity (task description vs edge past task titles)
    
    Resource constraints are handled separately - NOT used for semantic similarity.
    """
    
    def __init__(self, embedder: EdgeEmbedder, vector_store: VectorStore):
        self.embedder = embedder
        self.vector_store = vector_store
        print("✓ SemanticRetriever initialized")
    
    def _build_task_query(self, task: Dict) -> str:
        """
        Create searchable text from task — description only, no noise.
        
        Matches the same style as indexed chunks (pure task title/description).
        """
        # FIX 1: Use only description — same style as indexed chunks
        description = task.get('description', '')
        return description
    
    def retrieve_for_task(self, task: Dict, top_k: int = 5) -> List[Dict]:
        """
        Retrieve relevant edges for a task using semantic similarity.
        
        For each edge, takes the BEST matching chunk (not average).
        Uses correct cosine similarity formula for normalized embeddings.
        """
        # Step 1: Build query text (description only)
        query_text = self._build_task_query(task)
        
        # Step 2: Embed task query
        query_embedding = self.embedder.embed_text(query_text)
        
        # Step 3: Search FAISS — get enough results to cover all edges
        search_k = min(top_k * 5, 50)
        raw_results = self.vector_store.search(query_embedding, top_k=search_k)
        
        # Step 4: Group chunks by edge_id, keep BEST match per edge
        edge_results = {}
        
        for distance, metadata, _ in raw_results:
            if not metadata or 'edge_id' not in metadata:
                continue
            
            edge_id = metadata['edge_id']
            
            # FIX 2: Correct cosine similarity for normalized embeddings
            # L2² = 2(1 - cosine) → cosine = 1 - L2²/2
            similarity = 1.0 - (distance / 2.0)
            similarity = max(0.0, min(1.0, similarity))  # Clamp to [0, 1]
            
            if edge_id not in edge_results:
                edge_results[edge_id] = {
                    'best_similarity': similarity,
                    'best_chunk': metadata,
                    'all_chunks': [metadata],
                    'all_similarities': [similarity]
                }
            else:
                edge_results[edge_id]['all_chunks'].append(metadata)
                edge_results[edge_id]['all_similarities'].append(similarity)
                # FIX 3: Take BEST match, not average
                if similarity > edge_results[edge_id]['best_similarity']:
                    edge_results[edge_id]['best_similarity'] = similarity
                    edge_results[edge_id]['best_chunk'] = metadata
        
        # Step 5: Build output
        final_results = []
        
        for edge_id, data in edge_results.items():
            result = {
                "edge_id": edge_id,
                "relevance_score": float(data['best_similarity']),
                "matched_chunks": data['all_chunks'],
                "best_chunk": data['best_chunk'],
                "metadata": data['best_chunk']
            }
            final_results.append(result)
        
        # Step 6: Sort by best similarity descending
        final_results.sort(key=lambda x: x['relevance_score'], reverse=True)
        
        return final_results[:top_k]
    
    def retrieve_similar_edges(self, reference_edge_id: str, top_k: int = 5) -> List[Dict]:
        """Find edges similar to a reference edge."""
        reference_chunks = []
        
        for vector_id, metadata in self.vector_store.metadata_store.items():
            if metadata.get('edge_id') == reference_edge_id:
                reference_chunks.append(metadata)
        
        if not reference_chunks:
            print(f"⚠ No chunks found for edge {reference_edge_id}")
            return []
        
        query_text = f"Similar to edge {reference_edge_id}"
        query_embedding = self.embedder.embed_text(query_text)
        raw_results = self.vector_store.search(query_embedding, top_k=top_k * 2)
        
        edge_results = {}
        
        for distance, metadata, _ in raw_results:
            if not metadata:
                continue
            
            edge_id = metadata['edge_id']
            if edge_id == reference_edge_id:
                continue
            
            similarity = 1.0 - (distance / 2.0)
            similarity = max(0.0, min(1.0, similarity))
            
            if edge_id not in edge_results:
                edge_results[edge_id] = {'best_similarity': similarity, 'metadata': metadata}
            elif similarity > edge_results[edge_id]['best_similarity']:
                edge_results[edge_id]['best_similarity'] = similarity
        
        final_results = []
        for edge_id, data in edge_results.items():
            final_results.append({
                "edge_id": edge_id,
                "relevance_score": float(data['best_similarity']),
                "reason": "Similar task history profile"
            })
        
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
        Hybrid search: Semantic similarity based on historical edge task titles.
        
        Similarity = task description vs. what tasks each edge has previously completed.
        Resources are NOT part of semantic matching.
        """
        if filters is None:
            filters = {}
        
        print(f"  🔍 Hybrid Search (Constrained to Prefiltered Edges):")
        if eligible_edge_ids:
            print(f"     • Search scope: ONLY {len(eligible_edge_ids)} prefiltered edges ({eligible_edge_ids})")
        else:
            print(f"     • Search scope: ALL edges (no geographic prefilter applied)")
        print(f"     • Task: {task.get('category', 'unknown')} - {task.get('description', 'N/A')[:60]}")
        
        # Step 1: Semantic search
        semantic_results = self.retrieve_for_task(task, top_k=20)
        
        if not semantic_results:
            print("     ⚠️ No results from semantic search")
            return []
        
        print(f"     ✓ Semantic search returned {len(semantic_results)} candidates from INDEX")
        
        # Step 2: Filter to eligible edges
        if eligible_edge_ids:
            semantic_results = [r for r in semantic_results if r['edge_id'] in eligible_edge_ids]
            print(f"     ✓ After geographic prefilter → {len(semantic_results)} candidates remain")
            
            if not semantic_results:
                print("     ⚠️ No results match prefiltered edges!")
                return []
        
        # Step 3: Load full edge specs
        try:
            with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'edges_collected_data.json'), 'r', encoding='utf-8-sig') as f:
                all_edges_data = json.load(f).get('edges', [])
                edges_specs = {e['edge_id']: e for e in all_edges_data}
        except Exception as e:
            print(f"     ⚠️ Could not load edge specs: {e}")
            edges_specs = {}
        
        # Step 4: Build final results
        filtered_results = []
        
        for result in semantic_results:
            edge_id = result['edge_id']
            edge_specs = edges_specs.get(edge_id, {})
            specs = edge_specs.get('specs', {})
            performance = edge_specs.get('performance', {})
            expertise = edge_specs.get('expertise', {})
            
            cpu_cores = specs.get('cpu_cores', 0)
            ram_gb = specs.get('ram_gb', 0)
            bandwidth_mbps = specs.get('bandwidth_mbps', 0)
            
            cpu_pct = 10
            ram_pct = 15
            bandwidth_pct = 5
            
            cpu_available = cpu_cores * (1 - cpu_pct / 100)
            ram_available = ram_gb * (1 - ram_pct / 100)
            bandwidth_available = bandwidth_mbps * (1 - bandwidth_pct / 100)
            
            # Determine expertise match
            task_category = task.get('category', 'unknown')
            expertise_match = 'no history'
            success_rate = 0.0
            
            if task_category in expertise:
                expertise_match = task_category
                exp_data = expertise[task_category]
                success_rate = exp_data.get('success_rate', 0.0) if isinstance(exp_data, dict) else exp_data
            elif expertise:
                expertise_match = list(expertise.keys())[0]  # Show actual category, not 'general'
                rates = []
                for cat in expertise.values():
                    rate = cat.get('success_rate', 0.0) if isinstance(cat, dict) else cat
                    if 0 <= rate <= 100:
                        rates.append(rate)
                success_rate = (sum(rates) / len(rates)) if rates else 0.0

            # Show matched task title in output
            best_chunk = result.get('best_chunk', {})
            matched_category = best_chunk.get('matched_category', 'none')
            
            final_result = {
                "edge_id": edge_id,
                "relevance_score": result['relevance_score'],
                "expertise_match": expertise_match,
                "matched_category": matched_category,
                "success_rate": float(success_rate),
                "available_cpu_cores": cpu_available,
                "available_ram_gb": ram_available,
                "available_bandwidth_mbps": bandwidth_available,
                "matched_chunks": result['matched_chunks'],
                "chunk_types_found": list(set(c.get('chunk_type', 'unknown') for c in result['matched_chunks']))
            }
            
            filtered_results.append(final_result)
        
        # Step 5: Sort by relevance
        filtered_results.sort(key=lambda x: x['relevance_score'], reverse=True)
        
        # Step 6: Print results
        print(f"\n  ✨ Semantic Search Results (Top-{min(top_k, len(filtered_results))}):")
        for i, result in enumerate(filtered_results[:top_k], 1):
            print(f"     {i}. {result['edge_id']}: {result['relevance_score']:.1%} match")
            print(f"        └─ Best historical match: {result['matched_category']}")
            print(f"        └─ Edge expertise: {result['expertise_match']} ({result['success_rate']:.0f}% success)")
            print(f"        └─ Resources: {result['available_cpu_cores']:.1f} CPU, {result['available_ram_gb']:.1f}GB RAM")
        
        return filtered_results[:top_k]