"""
Geographic-based Prefiltering for Edge Task Assignment
Filters and ranks edge computing nodes based on:
- Region and zone matching
- Spatial proximity (KD-tree nearest-neighbor search)
- Top-K selection
"""

import math
import time
from typing import List, Dict

# Try to import KD-tree implementations. Prefer scipy's cKDTree, then sklearn's KDTree.
_KD_BACKEND = None
try:
    from scipy.spatial import cKDTree as _cKDTree
    _KD_BACKEND = "scipy"
except Exception:
    try:
        from sklearn.neighbors import KDTree as _SKKDTree
        _KD_BACKEND = "sklearn"
    except Exception:
        _KD_BACKEND = None


def rules_filter(task: Dict, edges: List[Dict]) -> List[Dict]:
    """
    STAGE 1: Filter edges based on region and zone (with fallback to be more lenient).
    
    Fast, deterministic filtering to remove geographically incompatible edges.
    Fallback: if no exact matches found, return edges in same region.
    """
    start_time = time.time()
    eligible_edges = []
    
    task_region = task.get("target_region")
    task_zone = task.get("target_zone")
    
    if not task_region or not task_zone:
        # No geographic constraints, accept all edges
        return edges
    
    # STAGE 1A: Try exact region + zone match
    for edge in edges:
        region_match = edge.get("region") == task_region
        zone_match = edge.get("zone") == task_zone
        
        if region_match and zone_match:
            eligible_edges.append(edge)
    
    # STAGE 1B: If no exact matches, fall back to region-only match (more lenient)
    if not eligible_edges:
        for edge in edges:
            region_match = edge.get("region") == task_region
            if region_match:
                eligible_edges.append(edge)
    
    # STAGE 1C: If still no matches, accept all edges (worst case fallback)
    if not eligible_edges:
        eligible_edges = edges
    
    elapsed = time.time() - start_time
    print(f"  🔍 Rules-based filtering: {elapsed*1000:.4f} ms | Found {len(eligible_edges)} eligible edges")
    
    return eligible_edges


def calculate_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate Euclidean distance between two geographic points."""
    return math.sqrt((lat2 - lat1) ** 2 + (lon2 - lon1) ** 2)


def spatial_filter(task: Dict, edges: List[Dict], top_k: int = 5) -> List[Dict]:
    """
    STAGE 2: Filter and rank edges by geographic distance using KD-tree.
    
    Uses KD-tree for efficient nearest-neighbor queries.
    Falls back to brute-force if no KD-tree implementation available.
    """
    start_time = time.time()
    
    if not edges:
        return []
    
    task_lat = task.get("target_latitude")
    task_lon = task.get("target_longitude")
    
    if not task_lat or not task_lon:
        # No geographic coordinates, return all edges as-is
        return edges
    
    num_candidates = min(top_k, len(edges))
    
    # Prepare points as (latitude, longitude)
    points = [(e.get("latitude", 0), e.get("longitude", 0)) for e in edges]
    query_point = (task_lat, task_lon)
    
    # Use KD-tree if available
    if _KD_BACKEND == "scipy":
        tree = _cKDTree(points)
        dists, idxs = tree.query([query_point], k=num_candidates)
        
        # Ensure proper format
        dists = dists[0] if hasattr(dists, '__len__') else [dists]
        idxs = idxs[0] if hasattr(idxs, '__len__') else [idxs]
        
        result = []
        for dist, idx in zip(dists, idxs):
            i = int(idx)
            edge_copy = edges[i].copy()
            edge_copy["distance"] = float(dist)
            result.append(edge_copy)
        
        elapsed = time.time() - start_time
        print(f"  🗺️ Spatial filtering (KD-tree via {_KD_BACKEND}): {elapsed*1000:.4f} ms | Top-{num_candidates}")
        return result
    
    elif _KD_BACKEND == "sklearn":
        tree = _SKKDTree(points)
        dists, idxs = tree.query([query_point], k=num_candidates)
        
        dists = dists[0] if hasattr(dists, '__len__') else [dists]
        idxs = idxs[0] if hasattr(idxs, '__len__') else [idxs]
        
        result = []
        for dist, idx in zip(dists, idxs):
            i = int(idx)
            edge_copy = edges[i].copy()
            edge_copy["distance"] = float(dist)
            result.append(edge_copy)
        
        elapsed = time.time() - start_time
        print(f"  🗺️ Spatial filtering (KD-tree via {_KD_BACKEND}): {elapsed*1000:.4f} ms | Top-{num_candidates}")
        return result
    
    else:
        # Brute-force fallback
        edges_with_distance = []
        for edge in edges:
            edge_lat = edge.get("latitude", 0)
            edge_lon = edge.get("longitude", 0)
            dist = calculate_distance(edge_lat, edge_lon, task_lat, task_lon)
            
            edge_copy = edge.copy()
            edge_copy["distance"] = dist
            edges_with_distance.append(edge_copy)
        
        edges_with_distance.sort(key=lambda x: x["distance"])
        
        elapsed = time.time() - start_time
        print(f"  🗺️ Spatial filtering (brute-force): {elapsed*1000:.4f} ms | Top-{num_candidates}")
        return edges_with_distance[:num_candidates]


def get_prefiltered_edges(task: Dict, edges: List[Dict], top_k: int = 5) -> List[Dict]:
    """
    Main prefiltering pipeline.
    
    STAGE 1: Rules-based filtering (region + zone)
    STAGE 2: Spatial filtering with KD-tree (top-K by distance)
    
    Returns: Top-K edges sorted by distance to task target location
    """
    print(f"\n📍 Starting prefiltering for task {task.get('task_id')}...")
    total_start = time.time()
    
    # Stage 1: Rules-based filtering
    rule_edges = rules_filter(task, edges)
    
    if not rule_edges:
        print(f"  ⚠️ No eligible edges found after region/zone filtering")
        print(f"  ℹ️ Task requires: region={task.get('target_region')}, zone={task.get('target_zone')}")
        print(f"  ⏱️ Total prefiltering: {(time.time()-total_start)*1000:.4f} ms\n")
        return []
    
    # Stage 2: Spatial filtering (KD-tree)
    spatial_edges = spatial_filter(task, rule_edges, top_k=top_k)
    
    total_elapsed = time.time() - total_start
    print(f"  ✅ Prefiltering complete: {len(spatial_edges)} edges selected")
    print(f"  ⏱️ Total prefiltering time: {total_elapsed*1000:.4f} ms\n")
    
    return spatial_edges
