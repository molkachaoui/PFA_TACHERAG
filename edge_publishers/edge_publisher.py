import paho.mqtt.client as mqtt
import json
import time
import random
import sys
import os
from datetime import datetime

# Ajouter le dossier parent au path pour importer config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.mqtt_config import *

class EdgePublisher:
    def __init__(self, edge_id, broker=MQTT_BROKER, port=MQTT_PORT):
        self.edge_id = edge_id
        self.broker = broker
        self.port = port
        self.client = mqtt.Client(client_id=f"Edge_{edge_id}")
        
        # Charger les ressources depuis le fichier JSON ou initialiser
        self.resources = self.load_or_initialize_resources()
        
        # Tâches assignées à cet edge
        self.assigned_tasks = []
        
        # Callbacks
        self.client.on_connect = self.on_connect
        self.client.on_publish = self.on_publish
        self.client.on_message = self.on_message
        
    def load_or_initialize_resources(self):
        """Charger les ressources depuis edges_data.json ou initialiser"""
        try:
            data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'edges_data.json')
            with open(data_path, 'r', encoding='utf-8-sig') as f:
                data = json.load(f)
                
            # Chercher l'edge correspondant
            for edge in data['edges']:
                if edge['edge_id'] == self.edge_id:
                    print(f"✅ Loaded resources for {self.edge_id} from edges_data.json")
                    return {
                        "edge_id": edge['edge_id'],
                        "cpu_total": edge['cpu_total'],
                        "cpu_available": edge['cpu_available'],
                        "ram_total": edge['ram_total'],
                        "ram_available": edge['ram_available'],
                        "bandwidth_total": edge['bandwidth_total'],
                        "bandwidth_available": edge['bandwidth_available'],
                        "charge": edge.get('charge', 0),
                        "status": edge.get('status', 'active'),
                        "location": edge.get('location', 'Unknown'),
                        "tasks_assigned": edge.get('tasks_assigned', []),
                        "timestamp": time.time()
                    }
        except Exception as e:
            print(f"⚠️  Could not load from file: {e}")
        
        # Si pas trouvé, initialiser avec des valeurs par défaut
        return self.initialize_default_resources()
    
    def initialize_default_resources(self):
        """Initialiser les ressources avec des valeurs par défaut"""
        resources = {
            "edge_id": self.edge_id,
            "cpu_total": random.randint(4, 16),
            "cpu_available": 0,
            "ram_total": random.randint(8, 32),
            "ram_available": 0,
            "bandwidth_total": random.randint(100, 1000),
            "bandwidth_available": 0,
            "charge": 0,
            "status": "active",
            "location": "Unknown",
            "tasks_assigned": [],
            "timestamp": time.time()
        }
        
        # Initialiser les ressources disponibles (entre 50% et 90% du total)
        resources["cpu_available"] = round(resources["cpu_total"] * random.uniform(0.5, 0.9), 2)
        resources["ram_available"] = round(resources["ram_total"] * random.uniform(0.5, 0.9), 2)
        resources["bandwidth_available"] = round(resources["bandwidth_total"] * random.uniform(0.5, 0.9), 2)
        
        # Calculer la charge
        self.calculate_charge(resources)
        
        print(f"✅ Initialized default resources for {self.edge_id}")
        return resources
    
    def calculate_charge(self, resources):
        """Calculer la charge de l'edge"""
        cpu_usage = (resources["cpu_total"] - resources["cpu_available"]) / resources["cpu_total"]
        ram_usage = (resources["ram_total"] - resources["ram_available"]) / resources["ram_total"]
        resources["charge"] = round((cpu_usage + ram_usage) / 2 * 100, 2)
    
    def on_connect(self, client, userdata, flags, rc):
        if rc == 0: # connexion réussie
            print(f"✅ Edge {self.edge_id} connected to MQTT Broker!")
            # S'abonner au topic pour recevoir des tâches
            task_topic = TOPIC_TASK_ASSIGNMENT.format(edge_id=self.edge_id)
            self.client.subscribe(task_topic)
            print(f"📥 Subscribed to: {task_topic}")
        else:
            print(f"❌ Failed to connect, return code {rc}")
    
    def on_publish(self, client, userdata, mid):
        print(f"📤 [{self.edge_id}] Resources published (mid: {mid})")
    
    def on_message(self, client, userdata, msg):
        """Recevoir des tâches assignées"""
        try:
            task = json.loads(msg.payload.decode())
            print(f"\n🎯 [{self.edge_id}] Received task assignment:")
            print(f"   Task ID: {task['task_id']}")
            print(f"   CPU Required: {task['cpu_required']} cores")
            print(f"   RAM Required: {task['ram_required']} GB")
            print(f"   Bandwidth Required: {task['bandwidth_required']} Mbps")
            
            # Assigner la tâche
            self.assign_task(task)
            
        except Exception as e:
            print(f"❌ Error processing task: {e}")
    
    def assign_task(self, task):
        """Assigner une tâche et mettre à jour les ressources"""
        # Réduire les ressources disponibles
        self.resources["cpu_available"] -= task["cpu_required"]
        self.resources["ram_available"] -= task["ram_required"]
        self.resources["bandwidth_available"] -= task["bandwidth_required"]
        
        # Ajouter la tâche à la liste
        self.assigned_tasks.append(task["task_id"])
        self.resources["tasks_assigned"] = self.assigned_tasks
        
        # Recalculer la charge
        self.calculate_charge(self.resources)
        
        print(f"✅ [{self.edge_id}] Task {task['task_id']} assigned successfully")
        print(f"   Remaining: CPU={self.resources['cpu_available']:.2f}, "
              f"RAM={self.resources['ram_available']:.2f}, "
              f"BW={self.resources['bandwidth_available']:.2f}")
        
        # Publish the updated resources immediately so the update is recorded
        self.publish_resources()
        
        # Publier le statut de la tâche
        self.publish_task_status(task["task_id"], "running")
    
    def publish_task_status(self, task_id, status):
        """Publier le statut d'une tâche"""
        topic = TOPIC_TASK_STATUS.format(task_id=task_id)
        payload = json.dumps({
            "task_id": task_id,
            "edge_id": self.edge_id,
            "status": status,
            "timestamp": time.time()
        })
        self.client.publish(topic, payload, qos=QOS_LEVEL)
    
    def update_resources(self):
        """Simuler des changements dans les ressources disponibles"""
        # Petite variation aléatoire (simulation d'utilisation dynamique)
        variance = EDGE_UPDATE_VARIANCE
        
        self.resources["cpu_available"] = max(0, min(
            self.resources["cpu_total"],
            self.resources["cpu_available"] + random.uniform(-variance, variance)
        ))
        
        self.resources["ram_available"] = max(0, min(
            self.resources["ram_total"],
            self.resources["ram_available"] + random.uniform(-variance * 2, variance * 2)
        ))
        
        self.resources["bandwidth_available"] = max(0, min(
            self.resources["bandwidth_total"],
            self.resources["bandwidth_available"] + random.uniform(-variance * 20, variance * 20)
        ))
        
        # Recalculer la charge
        self.calculate_charge(self.resources)
        
        # Mettre à jour le timestamp
        self.resources["timestamp"] = time.time()
        
        # Arrondir pour l'affichage
        self.resources["cpu_available"] = round(self.resources["cpu_available"], 2)
        self.resources["ram_available"] = round(self.resources["ram_available"], 2)
        self.resources["bandwidth_available"] = round(self.resources["bandwidth_available"], 2)
    
    def publish_resources(self):
        """Publier les ressources sur le topic MQTT et mettre à jour edges_collected_data.json"""
        # Publish via MQTT
        topic = TOPIC_EDGE_RESOURCES.format(edge_id=self.edge_id)
        payload = json.dumps(self.resources)
        result = self.client.publish(topic, payload, qos=QOS_LEVEL)
        
        # Update edges_collected_data.json with only resource updates
        self.update_edges_collected_data()
        
        return result
    
    def update_edges_collected_data(self):
        """Update only the resource portion of edges_collected_data.json (called every publish cycle)."""
        try:
            data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'edges_collected_data.json')
            
            # Load current data
            with open(data_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Find and update this edge's resource section ONLY
            for edge in data.get('edges', []):
                if edge['edge_id'] == self.edge_id:
                    # Update only current_load and last_updated timestamp
                    # DO NOT touch expertise, performance, or recent_tasks
                    edge['current_load'] = {
                        "cpu_pct": round((1 - (self.resources['cpu_available'] / self.resources['cpu_total'])) * 100, 2) if self.resources['cpu_total'] > 0 else 0,
                        "ram_pct": round((1 - (self.resources['ram_available'] / self.resources['ram_total'])) * 100, 2) if self.resources['ram_total'] > 0 else 0,
                        "bandwidth_pct": round((1 - (self.resources['bandwidth_available'] / self.resources['bandwidth_total'])) * 100, 2) if self.resources['bandwidth_total'] > 0 else 0,
                        "status": self.resources.get('status', 'active')
                    }
                    break
            
            # Update global timestamp
            data['last_updated'] = datetime.now().isoformat()
            
            # Write back - only resources updated, historical data preserved
            with open(data_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2)
        
        except Exception as e:
            print(f"⚠️  Could not update edges_collected_data.json: {e}")
    
    
    def start(self):
        """Démarrer le publisher"""
        print(f"\n{'='*70}")
        print(f"🚀 Starting Edge {self.edge_id} Publisher")
        print(f"{'='*70}")
        print(f"📍 Location: {self.resources.get('location', 'Unknown')}")
        print(f"📊 Initial Resources:")
        print(f"   CPU:       {self.resources['cpu_available']}/{self.resources['cpu_total']} cores")
        print(f"   RAM:       {self.resources['ram_available']}/{self.resources['ram_total']} GB")
        print(f"   Bandwidth: {self.resources['bandwidth_available']}/{self.resources['bandwidth_total']} Mbps")
        print(f"   Charge:    {self.resources['charge']}%")
        print(f"{'='*70}\n")
        
        # Connexion au broker
        try:
            self.client.connect(self.broker, self.port, MQTT_KEEPALIVE)
            self.client.loop_start()
            
            print(f"📤 Publishing resources every {EDGE_PUBLISH_INTERVAL} seconds...")
            print(f"📁 Updating edges_collected_data.json with resource changes...")
            print(f"📚 Historical data (expertise, performance, recent_tasks) preserved\n")
            print(f"Press Ctrl+C to stop\n")
            
            while True:
                # Mettre à jour les ressources (simulation)
                self.update_resources()
                
                # Publier les ressources actuelles (MQTT + update JSON file)
                self.publish_resources()
                
                # Attendre
                time.sleep(EDGE_PUBLISH_INTERVAL)
                
        except KeyboardInterrupt:
            print(f"\n🛑 Edge {self.edge_id} Publisher stopped")
            self.client.loop_stop()
            self.client.disconnect()
        except Exception as e:
            print(f"❌ Error: {e}")
            self.client.loop_stop()
            self.client.disconnect()

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python edge_publisher.py <edge_id>")
        print("Example: python edge_publisher.py E1")
        sys.exit(1)
    
    edge_id = sys.argv[1]
    edge = EdgePublisher(edge_id)
    edge.start()