import paho.mqtt.client as mqtt
import json
import time
import sys
import os
from datetime import datetime

# Ajouter le dossier parent au path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.mqtt_config import *
from edge_server.task_scheduler import TaskScheduler
from tasks.task_generator import TaskGenerator

class TaskManager:
    """
    Gestionnaire de tâches qui:
    1. Reçoit les ressources des edges
    2. Charge/génère des tâches
    3. Utilise le scheduler pour assigner les tâches (avec LLM!)
    4. Publie les assignations via MQTT
    """
    
    def __init__(self, broker=MQTT_BROKER, port=MQTT_PORT, algorithm="llm"):
        self.broker = broker
        self.port = port
        self.client = mqtt.Client(client_id="TaskManager")
        
        # Scheduler et générateur
        self.scheduler = TaskScheduler(algorithm=algorithm)
        self.task_generator = TaskGenerator()
        
        # Données
        self.edges_resources = {}
        self.all_edges_data = []  # Pour prefiltering géographique
        self.tasks = []
        self.assigned_tasks = {}
        
        # Charger les données des edges (pour prefiltering)
        self._load_edges_data()
        
        # Callbacks
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message
        
    def on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            print("="*70)
            print("✅ Task Manager connected to MQTT Broker!")
            print("="*70)
            
            # S'abonner aux ressources des edges
            self.client.subscribe(TOPIC_ALL_EDGES)
            print(f"📥 Subscribed to: {TOPIC_ALL_EDGES}\n")
        else:
            print(f"❌ Failed to connect, return code {rc}")
    
    def _load_edges_data(self):
        """Charger les données géographiques des edges depuis edges_data.json"""
        try:
            edges_data_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                'data',
                'edges_data.json'
            )
            print(f"\n🔍 Looking for edges_data.json at: {edges_data_path}")
            
            if not os.path.exists(edges_data_path):
                print(f"   ⚠️ File NOT found at {edges_data_path}")
                print(f"   Current working directory: {os.getcwd()}")
                self.all_edges_data = []
                return
            
            with open(edges_data_path, 'r', encoding='utf-8-sig') as f:
                data = json.load(f)
                # Extract from "edges" list
                self.all_edges_data = data.get('edges', [])
                if self.all_edges_data:
                    print(f"   ✅ Loaded geographic data for {len(self.all_edges_data)} edges")
                    # Show sample
                    sample_edge = self.all_edges_data[0]
                    print(f"      Sample: {sample_edge['edge_id']} at ({sample_edge.get('latitude')}, {sample_edge.get('longitude')})")
                else:
                    print(f"   ⚠️ No edges found in data")
        except Exception as e:
            print(f"   ❌ Error loading edges_data.json: {e}")
            import traceback
            traceback.print_exc()
            self.all_edges_data = []
    
    def on_message(self, client, userdata, msg):
        """Recevoir les ressources des edges"""
        try:
            if msg.topic.startswith("edge/") and msg.topic.endswith("/resources"):
                payload = json.loads(msg.payload.decode())
                edge_id = payload["edge_id"]
                self.edges_resources[edge_id] = payload
                
        except Exception as e:
            print(f"❌ Error processing message: {e}")
    
    def load_tasks(self, filepath='data/tasks_data.json'):
        """Charger les tâches depuis un fichier"""
        self.tasks = self.task_generator.load_tasks_from_file(filepath)
        return len(self.tasks)
    
    def generate_tasks(self, count=5):
        """Générer de nouvelles tâches"""
        new_tasks = self.task_generator.generate_multiple_tasks(count)
        self.tasks.extend(new_tasks)
        print(f"✅ Generated {count} new tasks")
        return new_tasks
    
    def assign_task(self, task):
        """
        Assigner une tâche à un edge
        
        Pipeline:
        1. Geographic Prefiltering (region/zone/spatial KD-tree)
        2. LLM scheduling (on prefiltered edges)
        3. Assignment
        
        Returns:
            True si assignée, False sinon
        """
        # Construire un dict: {edge_id: [list of assigned task_ids]}
        assigned_tasks_per_edge = {}
        for assigned_task_id, assignment in self.assigned_tasks.items():
            edge_id = assignment['edge']
            if edge_id not in assigned_tasks_per_edge:
                assigned_tasks_per_edge[edge_id] = []
            assigned_tasks_per_edge[edge_id].append(assigned_task_id)
        
        # Trouver le meilleur edge avec prefiltering + LLM!
        best_edge = self.scheduler.find_best_edge(
            task, 
            self.edges_resources, 
            assigned_tasks_per_edge,
            self.all_edges_data  # ← Pass geographic data for prefiltering
        )
        
        if best_edge is None:
            print(f"⚠️  No suitable edge found for task {task['task_id']}")
            return False
        
        # Mettre à jour la tâche
        task['assigned_edge'] = best_edge
        task['status'] = 'assigned'
        
        # Publier l'assignation via MQTT
        topic = TOPIC_TASK_ASSIGNMENT.format(edge_id=best_edge)
        payload = json.dumps(task)
        self.client.publish(topic, payload, qos=QOS_LEVEL)
        
        # Enregistrer l'assignation
        self.assigned_tasks[task['task_id']] = {
            'task': task,
            'edge': best_edge,
            'assigned_at': time.time()
        }
        
        print(f"✅ Task {task['task_id']} assigned to {best_edge}")
        print(f"   CPU Required: {task['cpu_required']} cores")
        print(f"   RAM Required: {task['ram_required']} GB")
        print(f"   Bandwidth Required: {task['bandwidth_required']} Mbps")
        print(f"   Priority: {task['priority']}\n")
        
        return True
    
    def assign_all_pending_tasks(self):
        """Assigner toutes les tâches en attente"""
        pending_tasks = [t for t in self.tasks if t['status'] == 'pending']
        
        if not pending_tasks:
            print("⚠️  No pending tasks to assign")
            return
        
        print(f"\n{'='*70}")
        print(f"🎯 Assigning {len(pending_tasks)} pending tasks...")
        print(f"{'='*70}\n")
        
        assigned_count = 0
        failed_count = 0
        
        for task in pending_tasks:
            if self.assign_task(task):
                assigned_count += 1
                time.sleep(1)  # Petit délai entre les assignations
            else:
                failed_count += 1
        
        print(f"\n{'='*70}")
        print(f"📊 Assignment Summary:")
        print(f"   Assigned: {assigned_count}")
        print(f"   Failed:   {failed_count}")
        print(f"{'='*70}\n")
    
    def display_tasks(self):
        """Afficher toutes les tâches"""
        if not self.tasks:
            print("\n⚠️  No tasks loaded")
            return
        
        print(f"\n{'='*70}")
        print(f"📋 TASKS LIST ({len(self.tasks)} total)")
        print(f"{'='*70}")
        
        for task in self.tasks:
            status_icon = "✅" if task['status'] == 'assigned' else "⏳"
            print(f"\n{status_icon} {task['task_id']} - {task['description']}")
            print(f"   CPU:       {task['cpu_required']} cores")
            print(f"   RAM:       {task['ram_required']} GB")
            print(f"   Bandwidth: {task['bandwidth_required']} Mbps")
            print(f"   Priority:  {task['priority']}")
            print(f"   Status:    {task['status']}")
            if task.get('assigned_edge'):
                print(f"   Assigned:  {task['assigned_edge']}")
        
        print(f"{'='*70}\n")
    
    def display_edges(self):
        """Afficher l'état des edges"""
        if not self.edges_resources:
            print("\n⚠️  No edges data available")
            return
        
        print(f"\n{'='*70}")
        print(f"📊 EDGES STATUS ({len(self.edges_resources)} edges)")
        print(f"{'='*70}")
        
        for edge_id in sorted(self.edges_resources.keys()):
            resources = self.edges_resources[edge_id]
            print(f"\n{edge_id}:")
            print(f"   CPU:       {resources['cpu_available']:.2f} / {resources['cpu_total']} cores")
            print(f"   RAM:       {resources['ram_available']:.2f} / {resources['ram_total']} GB")
            print(f"   Bandwidth: {resources['bandwidth_available']:.0f} / {resources['bandwidth_total']} Mbps")
            print(f"   Charge:    {resources['charge']:.2f}%")
        
        print(f"{'='*70}\n")
    
    def start_interactive(self):
        """Mode interactif"""
        print("\n" + "="*70)
        print("🚀 Starting Task Manager (Interactive Mode)")
        print("="*70 + "\n")
        
        # Connexion au broker
        self.client.connect(self.broker, self.port, MQTT_KEEPALIVE)
        self.client.loop_start()
        
        print("⏳ Waiting for edges data...")
        time.sleep(3)
        
        if not self.edges_resources:
            print("⚠️  No edges detected. Make sure edges are running!")
            print("   Start edges with: python -m edge_publishers.edge_publisher E1")
        
        while True:
            print("\n" + "="*70)
            print("TASK MANAGER MENU")
            print("="*70)
            print("1. Load tasks from file")
            print("2. Generate random tasks")
            print("3. Display tasks")
            print("4. Display edges status")
            print("5. Assign all pending tasks")
            print("6. Assign single task")
            print("7. Change scheduling algorithm")
            print("8. Exit")
            print("="*70)
            
            choice = input("\nEnter your choice (1-8): ").strip()
            
            if choice == '1':
                count = self.load_tasks()
                print(f"✅ Loaded {count} tasks")
                
            elif choice == '2':
                count = input("How many tasks to generate? (default: 5): ").strip()
                count = int(count) if count.isdigit() else 5
                self.generate_tasks(count)
                
            elif choice == '3':
                self.display_tasks()
                
            elif choice == '4':
                self.display_edges()
                
            elif choice == '5':
                self.assign_all_pending_tasks()
                
            elif choice == '6':
                pending = [t for t in self.tasks if t['status'] == 'pending']
                if not pending:
                    print("⚠️  No pending tasks")
                else:
                    print("\nPending tasks:")
                    for i, t in enumerate(pending):
                        print(f"{i+1}. {t['task_id']} - {t['description']}")
                    
                    idx = input("\nSelect task number: ").strip()
                    if idx.isdigit() and 1 <= int(idx) <= len(pending):
                        self.assign_task(pending[int(idx)-1])
                    else:
                        print("❌ Invalid selection")
            
            elif choice == '7':
                # 🔧 MODIFIÉ: Menu avec option LLM
                print("\n🤖 Algorithmes d'ordonnancement disponibles:")
                print("="*70)
                print("1. llm          - Intelligence Artificielle (RECOMMANDÉ!) 🤖")
                print("2. best_fit     - Minimise le gaspillage de ressources")
                print("3. first_fit    - Premier edge disponible (rapide)")
                print("4. load_balance - Équilibre la charge entre edges")
                print("="*70)
                
                algo_choice = input("\nChoisir algorithme (1-4): ").strip()
                algorithms = {
                    '1': 'llm',
                    '2': 'best_fit',
                    '3': 'first_fit',
                    '4': 'load_balance'
                }
                
                if algo_choice in algorithms:
                    self.scheduler.algorithm = algorithms[algo_choice]
                    print(f"\n✅ Algorithme changé vers: {self.scheduler.algorithm}")
                    
                    # Si on active LLM, réinitialiser le client
                    if algorithms[algo_choice] == 'llm':
                        try:
                            from edge_server.llm_client import OllamaLLMClient
                            self.scheduler.llm_client = OllamaLLMClient()
                            print("🤖 Client LLM initialisé avec succès!")
                        except Exception as e:
                            print(f"⚠️  Erreur lors de l'init LLM: {e}")
                            print("   Fallback vers best_fit")
                            self.scheduler.algorithm = 'best_fit'
                else:
                    print("❌ Invalid selection")
            
            elif choice == '8':
                print("\n🛑 Stopping Task Manager...")
                self.client.loop_stop()
                self.client.disconnect()
                break
            
            else:
                print("❌ Invalid choice. Please enter 1-8")

if __name__ == "__main__":
    manager = TaskManager(algorithm="llm")  # 🔧 CHANGÉ: Mode LLM par défaut!
    
    try:
        manager.start_interactive()
    except KeyboardInterrupt:
        print("\n🛑 Task Manager stopped by user")
        manager.client.loop_stop()
        manager.client.disconnect()