import subprocess
import sys
import time

"""
Script pour lancer plusieurs edges en même temps
"""

def run_multiple_edges(edge_ids):
    """
    Lancer plusieurs edges en parallèle dans des processus séparés
    
    Args:
        edge_ids: Liste des IDs d'edges à lancer (ex: ['E1', 'E2', 'E3'])
    """
    processes = []
    
    print("🚀 Lancement de tous les edges...\n")
    
    for edge_id in edge_ids:
        print(f"   ▶️  Démarrage de {edge_id}...")
        
        # Lancer chaque edge dans un processus séparé
        process = subprocess.Popen(
            [sys.executable, '-m', 'edge_publishers.edge_publisher', edge_id],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1
        )
        
        processes.append((edge_id, process))
        time.sleep(1)  # Petit délai entre chaque démarrage
    
    print(f"\n✅ {len(edge_ids)} edges lancés!")
    print("📊 Surveillance des edges... (Ctrl+C pour arrêter)\n")
    
    try:
        # Surveiller les processus
        while True:
            for edge_id, process in processes:
                # Lire la sortie de chaque processus
                output = process.stdout.readline()
                if output:
                    print(f"[{edge_id}] {output.strip()}")
            
            time.sleep(0.1)
            
    except KeyboardInterrupt:
        print("\n\n🛑 Arrêt de tous les edges...")
        
        # Terminer tous les processus
        for edge_id, process in processes:
            print(f"   ⏹️  Arrêt de {edge_id}...")
            process.terminate()
            process.wait(timeout=5)
        
        print("✅ Tous les edges arrêtés proprement")


if __name__ == "__main__":
    # Lancer E1 à E10 par défaut (10 edges)
    edges_to_run = ['E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E7', 'E8', 'E9', 'E10']
    
    # Ou utiliser les arguments de ligne de commande
    if len(sys.argv) > 1:
        edges_to_run = sys.argv[1:]
    
    print(f"Edges à lancer: {', '.join(edges_to_run)}\n")
    run_multiple_edges(edges_to_run)