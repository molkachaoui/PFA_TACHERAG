"""
Task Scheduler avec Intelligence LLM + Geographic Prefiltering
Combines prefiltering (region/zone/spatial) with LLM decision-making
"""

import sys
import os

# Ajouter le dossier parent au path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Importer le client LLM
try:
    from edge_server.llm_client import GroqLLMClient
    LLM_AVAILABLE = True
except ImportError:
    print("⚠️  Module llm_client non trouvé. Mode LLM désactivé.")
    LLM_AVAILABLE = False

# Importer le prefiltering
try:
    from edges_prefiltering import get_prefiltered_edges
    PREFILTERING_AVAILABLE = True
except ImportError:
    print("⚠️  Module edges_prefiltering non trouvé. Prefiltering désactivé.")
    PREFILTERING_AVAILABLE = False


class TaskScheduler:
    """
    Ordonnanceur de tâches avec support LLM
    
    Modes disponibles:
    - "llm": Utilise l'intelligence artificielle (NOUVEAU!)
    - "best_fit": Minimise le gaspillage de ressources (ancien)
    - "first_fit": Premier edge disponible (ancien)
    - "load_balance": Équilibre la charge (ancien)
    """
    
    def __init__(self, algorithm="llm"):
        """
        Initialiser le scheduler
        
        Args:
            algorithm: Type d'algorithme
                - "llm": Intelligence artificielle (recommandé!)
                - "best_fit": Minimise gaspillage
                - "first_fit": Premier disponible
                - "load_balance": Équilibre charge
        """
        self.algorithm = algorithm
        
        # Si mode LLM, initialiser le client Groq
        self.llm_client = None
        if algorithm == "llm" and LLM_AVAILABLE:
            try:
                self.llm_client = GroqLLMClient()
                print(f"✅ Task Scheduler initialisé en mode LLM (Groq - IA Cloud)")
            except Exception as e:
                print(f"⚠️  Erreur lors de l'initialisation du LLM: {e}")
                print(f"   Fallback vers best_fit")
                self.algorithm = "best_fit"
        elif algorithm == "llm" and not LLM_AVAILABLE:
            print(f"⚠️  LLM non disponible, utilisation de best_fit")
            self.algorithm = "best_fit"
        else:
            print(f"✅ Task Scheduler initialisé en mode: {algorithm}")
    
    def find_best_edge(self, task, edges_resources, assigned_tasks_per_edge=None, all_edges_data=None):
        """
        Trouver le meilleur edge pour une tâche
        
        PIPELINE:
        1. Geographic Prefiltering (region/zone/spatial)
        2. LLM + RAG decision (sur edges pré-filtrés)
        
        Args:
            task: Dictionnaire contenant les besoins de la tâche
            edges_resources: Dictionnaire des ressources des edges
            assigned_tasks_per_edge: Dict {edge_id: [list of task_ids]}
            all_edges_data: List de tous les edges (pour prefiltering géographique)
            
        Returns:
            edge_id du meilleur edge ou None
        """
        
        if assigned_tasks_per_edge is None:
            assigned_tasks_per_edge = {}
        
        # ROUTER VERS LE BON ALGORITHME
        if self.algorithm == "llm":
            return self._llm_scheduling(task, edges_resources, assigned_tasks_per_edge, all_edges_data)
        elif self.algorithm == "best_fit":
            return self._best_fit(task, edges_resources)
        elif self.algorithm == "first_fit":
            return self._first_fit(task, edges_resources)
        elif self.algorithm == "load_balance":
            return self._load_balance(task, edges_resources)
        else:
            # Par défaut, utiliser best_fit
            return self._best_fit(task, edges_resources)
    
    # ========================================================================
    # NOUVEAU: ALGORITHME LLM (Intelligence Artificielle)
    # ========================================================================
    
    def _llm_scheduling(self, task, edges_resources, assigned_tasks_per_edge=None, all_edges_data=None):
        """
        Utiliser le LLM pour prendre une décision intelligente
        
        PIPELINE:
        STEP 1: Geographic Prefiltering (region + zone + spatial KD-tree)
        STEP 2: LLM consultation sur edges pré-filtrés
        STEP 3: Assignment
        
        Le LLM analyse:
        - Les besoins de la tâche
        - Les ressources disponibles (sur edges pré-filtrés)
        - L'historique de performance (RAG)
        - Les tâches assignées (charge globale)
        """
        
        if assigned_tasks_per_edge is None:
            assigned_tasks_per_edge = {}
        
        # Vérifier que le LLM est disponible
        if not self.llm_client:
            print("⚠️  LLM non disponible, fallback vers best_fit")
            return self._best_fit(task, edges_resources)
        
        # STEP 1: PREFILTERING géographique (region/zone/spatial)
        # ========================================================
        prefiltered_edges = None
        
        if PREFILTERING_AVAILABLE and all_edges_data:
            try:
                print(f"\n{'─'*70}")
                print(f"📍 STEP 1: Geographic Prefiltering")
                print(f"{'─'*70}")
                print(f"  ℹ️ Prefiltering available: {PREFILTERING_AVAILABLE}")
                print(f"  ℹ️ Edges data provided: {len(all_edges_data) if all_edges_data else 0} edges")
                
                # FILTER: Only prefilter from edges that are actually connected (have resources)
                connected_edges_data = [e for e in all_edges_data 
                                       if e.get('edge_id') in edges_resources or e.get('id') in edges_resources]
                print(f"  ℹ️ Connected edges: {len(connected_edges_data)} (from {len(all_edges_data)} total)")
                
                # Appliquer prefiltering (règles + KD-tree spatial) ONLY on connected edges
                prefiltered_edges = get_prefiltered_edges(task, connected_edges_data, top_k=5)
                
                if not prefiltered_edges:
                    print(f"  ⚠️ No edges passed geographic prefiltering!")
                    print(f"     Falling back to all edges")
                    prefiltered_edges = None
                else:
                    print(f"  ✅ Prefiltered to {len(prefiltered_edges)} edges:")
                    for edge in prefiltered_edges:
                        dist = edge.get("distance", "N/A")
                        edge_id = edge.get('edge_id') or edge.get('id')  # Handle both formats
                        print(f"     - {edge_id}: distance={dist:.4f}")
                
            except Exception as e:
                print(f"  ⚠️ Prefiltering error: {e}")
                import traceback
                traceback.print_exc()
                prefiltered_edges = None
        else:
            if not PREFILTERING_AVAILABLE:
                print(f"\n{'─'*70}")
                print(f"⚠️ Prefiltering NOT available (module not imported)")
                print(f"{'─'*70}")
            if not all_edges_data:
                print(f"\n{'─'*70}")
                print(f"⚠️ No geographic data provided (all_edges_data is None/empty)")
                print(f"   TaskManager needs to load edges_data.json")
                print(f"{'─'*70}")
        
        # ========================================================
        # STEP 2: LLM consultation
        # ========================================================
        print(f"\n{'─'*70}")
        print(f"🤖 STEP 2: LLM Scheduling (with RAG + Assigned Tasks)")
        print(f"{'─'*70}")
        
        # Si prefiltering réussit, utiliser seulement les edges pré-filtrés
        if prefiltered_edges:
            # Construire un dict des ressources pour les edges pré-filtrés
            prefiltered_resources = {}
            # Handle both "edge_id" and "id" field names
            prefiltered_ids = {e.get('edge_id') or e.get('id') for e in prefiltered_edges}
            
            for edge_id, resources in edges_resources.items():
                if edge_id in prefiltered_ids:
                    prefiltered_resources[edge_id] = resources
            
            edges_for_llm = prefiltered_resources
            print(f"  ℹ️ Using {len(edges_for_llm)} pre-filtered edges for LLM decision")
        else:
            edges_for_llm = edges_resources
            print(f"  ℹ️ Using all {len(edges_for_llm)} edges (no prefiltering)")
        
        try:
            print(f"  🤖 Consulting LLM...")
            
            decision = self.llm_client.decide_edge_for_task(task, edges_for_llm, assigned_tasks_per_edge)
            
            # Vérifier la décision
            if decision and decision.get('edge_id'):
                edge_id = decision['edge_id']
                
                # Vérifier que l'edge a vraiment assez de ressources
                if self._validate_edge_resources(task, edges_resources.get(edge_id)):
                    print(f"\n✅ LLM Decision (Prefiltered + RAG + Load Balance):")
                    print(f"   Edge: {edge_id}")
                    print(f"   Reasoning: {decision.get('reasoning', 'N/A')}")
                    print(f"   Confidence: {decision.get('confidence', 'N/A'):.0%}")
                    
                    # Show decision factors if available (v2.0 format)
                    if decision.get('decision_factors'):
                        factors = decision['decision_factors']
                        print(f"\n   📊 Decision Factors (v2.0):")
                        
                        # Helper to safely format values
                        def fmt(val):
                            if isinstance(val, (int, float)):
                                return f"{float(val):.2f}"
                            return str(val)
                        
                        print(f"      • Priority Score: {fmt(factors.get('priority_score', 'N/A'))} (25% weight)")
                        print(f"      • Expertise+Health: {fmt(factors.get('expertise_health_score', 'N/A'))} (25% weight)")
                        print(f"      • Load Balance: {fmt(factors.get('load_balance_score', 'N/A'))} (25% weight)")
                        print(f"      • Resources: {fmt(factors.get('resources_score', 'N/A'))} (20% weight)")
                        print(f"      • Latency: {fmt(factors.get('latency_score', 'N/A'))} (5% weight)")
                        print(f"      • Total Score: {fmt(factors.get('total_score', 'N/A'))}")
                    
                    if decision.get('llm_execution_time'):
                        print(f"   ⏱️ LLM time: {decision['llm_execution_time']}ms")
                    print(f"{'─'*80}\n")
                    return edge_id
                else:
                    print(f"⚠️  Edge {edge_id} lacks required resources!")
                    print(f"   Fallback to best_fit")
                    return self._best_fit(task, edges_resources)
            else:
                print("⚠️  LLM couldn't decide, using best_fit")
                return self._best_fit(task, edges_resources)
                
        except Exception as e:
            import traceback
            print(f"❌ LLM error: {e}")
            full_trace = traceback.format_exc()
            print(f"   📍 Full exception:")
            print(full_trace)
            print(f"   Fallback to best_fit")
            return self._best_fit(task, edges_resources)
    
    def _validate_edge_resources(self, task, edge_resources):
        """
        Vérifier qu'un edge a vraiment assez de ressources pour la tâche
        """
        if not edge_resources:
            return False
        
        return (edge_resources.get('cpu_available', 0) >= task.get('cpu_required', 0) and
                edge_resources.get('ram_available', 0) >= task.get('ram_required', 0) and
                edge_resources.get('bandwidth_available', 0) >= task.get('bandwidth_required', 0))
    
    # ========================================================================
    # ANCIENS ALGORITHMES (Gardés pour fallback)
    # ========================================================================
    
    def _best_fit(self, task, edges_resources):
        """
        Best Fit: Choisir l'edge avec le moins de ressources gaspillées
        """
        cpu_req = task.get('cpu_required', 0)
        ram_req = task.get('ram_required', 0)
        bw_req = task.get('bandwidth_required', 0)
        
        best_edge = None
        min_waste = float('inf')
        
        for edge_id, resources in edges_resources.items():
            # Vérifier si l'edge a assez de ressources
            if (resources['cpu_available'] >= cpu_req and
                resources['ram_available'] >= ram_req and
                resources['bandwidth_available'] >= bw_req):
                
                # Calculer le "gaspillage" normalisé (0-1)
                cpu_waste = (resources['cpu_available'] - cpu_req) / resources['cpu_total']
                ram_waste = (resources['ram_available'] - ram_req) / resources['ram_total']
                bw_waste = (resources['bandwidth_available'] - bw_req) / resources['bandwidth_total']
                
                total_waste = cpu_waste + ram_waste + bw_waste
                
                # Choisir l'edge avec le moins de gaspillage
                if total_waste < min_waste:
                    min_waste = total_waste
                    best_edge = edge_id
        
        return best_edge
    
    def _first_fit(self, task, edges_resources):
        """
        First Fit: Choisir le premier edge qui a assez de ressources
        """
        cpu_req = task.get('cpu_required', 0)
        ram_req = task.get('ram_required', 0)
        bw_req = task.get('bandwidth_required', 0)
        
        # Trier les edges par ID pour avoir un ordre déterministe
        for edge_id in sorted(edges_resources.keys()):
            resources = edges_resources[edge_id]
            
            # Vérifier si l'edge a assez de ressources
            if (resources['cpu_available'] >= cpu_req and
                resources['ram_available'] >= ram_req and
                resources['bandwidth_available'] >= bw_req):
                return edge_id
        
        return None
    
    def _load_balance(self, task, edges_resources):
        """
        Load Balance: Choisir l'edge avec la charge la plus faible
        """
        cpu_req = task.get('cpu_required', 0)
        ram_req = task.get('ram_required', 0)
        bw_req = task.get('bandwidth_required', 0)
        
        best_edge = None
        min_charge = float('inf')
        
        for edge_id, resources in edges_resources.items():
            # Vérifier si l'edge a assez de ressources
            if (resources['cpu_available'] >= cpu_req and
                resources['ram_available'] >= ram_req and
                resources['bandwidth_available'] >= bw_req):
                
                charge = resources.get('charge', 100)
                
                # Choisir l'edge avec la charge la plus faible
                if charge < min_charge:
                    min_charge = charge
                    best_edge = edge_id
        
        return best_edge
    
    # ========================================================================
    # FONCTION UTILITAIRE (Pour debug)
    # ========================================================================
    
    def get_scheduling_info(self, task, edges_resources):
        """
        Obtenir des informations détaillées sur le scheduling
        Utile pour le debug et l'analyse
        
        Returns:
            Dictionnaire avec les informations de scheduling
        """
        best_edge = self.find_best_edge(task, edges_resources)
        
        info = {
            "task_id": task.get('task_id'),
            "best_edge": best_edge,
            "algorithm": self.algorithm,
            "feasible_edges": []
        }
        
        cpu_req = task.get('cpu_required', 0)
        ram_req = task.get('ram_required', 0)
        bw_req = task.get('bandwidth_required', 0)
        
        # Lister tous les edges qui peuvent exécuter la tâche
        for edge_id, resources in edges_resources.items():
            if (resources['cpu_available'] >= cpu_req and
                resources['ram_available'] >= ram_req and
                resources['bandwidth_available'] >= bw_req):
                
                info["feasible_edges"].append({
                    "edge_id": edge_id,
                    "charge": resources.get('charge', 0),
                    "cpu_available": resources['cpu_available'],
                    "ram_available": resources['ram_available'],
                    "bandwidth_available": resources['bandwidth_available']
                })
        
        return info


# Test du scheduler si exécuté directement
if __name__ == "__main__":
    print("🧪 Test du Task Scheduler avec LLM\n")
    
    # Créer un scheduler en mode LLM
    scheduler = TaskScheduler(algorithm="llm")
    
    # Exemple de tâche
    task_example = {
        "task_id": "T_TEST",
        "description": "Machine learning inference task",
        "cpu_required": 4.0,
        "ram_required": 8.0,
        "bandwidth_required": 200,
        "priority": "high",
        "estimated_duration": 600
    }
    
    # Exemple d'edges
    edges_example = {
        "E1": {
            "edge_id": "E1",
            "location": "DataCenter_A",
            "cpu_total": 8,
            "cpu_available": 6.5,
            "ram_total": 16,
            "ram_available": 12.0,
            "bandwidth_total": 500,
            "bandwidth_available": 400,
            "charge": 25.5,
            "tasks_assigned": [],
            "tasks_completed": 5
        },
        "E2": {
            "edge_id": "E2",
            "location": "DataCenter_B",
            "cpu_total": 12,
            "cpu_available": 9.0,
            "ram_total": 24,
            "ram_available": 18.0,
            "bandwidth_total": 800,
            "bandwidth_available": 650,
            "charge": 32.0,
            "tasks_assigned": [],
            "tasks_completed": 8
        },
        "E3": {
            "edge_id": "E3",
            "location": "DataCenter_C",
            "cpu_total": 16,
            "cpu_available": 12.5,
            "ram_total": 32,
            "ram_available": 24.0,
            "bandwidth_total": 1000,
            "bandwidth_available": 800,
            "charge": 28.5,
            "tasks_assigned": [],
            "tasks_completed": 3
        }
    }
    
    # Test de décision
    print("="*70)
    print("TEST: Trouver le meilleur edge pour la tâche")
    print("="*70)
    
    best_edge = scheduler.find_best_edge(task_example, edges_example)
    
    if best_edge:
        print(f"\n✅ Résultat: Edge {best_edge} choisi!")
    else:
        print(f"\n❌ Aucun edge approprié trouvé")
    
    # Obtenir les infos détaillées
    info = scheduler.get_scheduling_info(task_example, edges_example)
    print(f"\nEdges capables d'exécuter la tâche: {len(info['feasible_edges'])}")
    for edge_info in info['feasible_edges']:
        print(f"  - {edge_info['edge_id']}: charge={edge_info['charge']}%")