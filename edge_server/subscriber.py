import paho.mqtt.client as mqtt
import json
import time
import sys
import os
from datetime import datetime
import random
from collections import defaultdict

# Ajouter le dossier parent au path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.mqtt_config import *

# Task categories and their typical resource profiles
TASK_CATEGORIES = {
    "image_processing": {
        "description": "Image filtering, enhancement, format conversion",
        "typical_cpu": (2, 4),
        "typical_ram": (2, 6),
        "typical_bandwidth": (50, 150)
    },
    "computer_vision": {
        "description": "Object detection, image classification, facial recognition",
        "typical_cpu": (4, 8),
        "typical_ram": (4, 12),
        "typical_bandwidth": (100, 300)
    },
    "ml_inference": {
        "description": "Machine learning model inference, predictions",
        "typical_cpu": (3, 6),
        "typical_ram": (3, 8),
        "typical_bandwidth": (50, 200)
    },
    "video_processing": {
        "description": "Video encoding, transcoding, streaming",
        "typical_cpu": (6, 12),
        "typical_ram": (8, 16),
        "typical_bandwidth": (200, 500)
    },
    "data_analytics": {
        "description": "Real-time data processing, aggregation, analytics",
        "typical_cpu": (2, 5),
        "typical_ram": (4, 10),
        "typical_bandwidth": (100, 250)
    },
    "iot_processing": {
        "description": "IoT sensor data processing, aggregation",
        "typical_cpu": (1, 3),
        "typical_ram": (1, 4),
        "typical_bandwidth": (20, 100)
    },
    "edge_ai": {
        "description": "AI model training, fine-tuning at edge",
        "typical_cpu": (8, 16),
        "typical_ram": (12, 24),
        "typical_bandwidth": (150, 400)
    }
}


class EdgeSubscriber:
    def __init__(self, broker=MQTT_BROKER, port=MQTT_PORT):
        self.broker = broker
        self.port = port
        self.client = mqtt.Client(client_id="EdgeServer_Subscriber")

        # Dictionnaire pour stocker les ressources de chaque edge
        self.edges_resources = {}

        # Dictionnaire pour stocker les statuts des tâches
        self.task_statuses = {}

        # Task metadata cache (pour enrichir les données historiques)
        self.task_metadata = {}

        # Chemin du fichier JSON pour sauvegarder les données des edges
        self.edges_json_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            'data',
            'edges_collected_data.json'
        )

        # Callbacks
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message

    # ------------------ MQTT CONNECTION ------------------
    def on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            print("="*70)
            print("✅ Edge Server Subscriber connected to MQTT Broker!")
            print("="*70)

            # S'abonner aux topics
            self.client.subscribe(TOPIC_ALL_EDGES)
            print(f"📥 Subscribed to: {TOPIC_ALL_EDGES}")

            # S'abonner aux statuts des tâches
            self.client.subscribe("task/+/status")
            print(f"📥 Subscribed to: task/+/status")
            
            # S'abonner aux métadonnées des tâches
            self.client.subscribe("task/+/metadata")
            print(f"📥 Subscribed to: task/+/metadata")
            
            print("="*70 + "\n")
        else:
            print(f"❌ Failed to connect, return code {rc}")

    # ------------------ MQTT MESSAGE HANDLER ------------------
    def on_message(self, client, userdata, msg):
        """Callback quand un message est reçu"""
        try:
            if msg.topic.startswith("edge/") and msg.topic.endswith("/resources"):
                self.handle_edge_resources(msg)
            elif msg.topic.startswith("task/") and msg.topic.endswith("/status"):
                self.handle_task_status(msg)
            elif msg.topic.startswith("task/") and msg.topic.endswith("/metadata"):
                self.handle_task_metadata(msg)
        except Exception as e:
            print(f"❌ Error processing message: {e}")

    # ------------------ TASK METADATA HANDLER ------------------
    def handle_task_metadata(self, msg):
        """Handle task metadata messages"""
        payload = json.loads(msg.payload.decode())
        task_id = payload["task_id"]
        self.task_metadata[task_id] = payload
        print(f"📝 Received metadata for {task_id}: {payload.get('category', 'unknown')}")

    # ------------------ SAVE JSON ------------------
    def save_edges_to_json(self):
        """Save edge data in RAG-optimized format for retrieval"""
        try:
            edges_data = {
                "last_updated": datetime.now().isoformat(),
                "total_edges": len(self.edges_resources),
                "edges": []
            }

            for edge_id, resources in self.edges_resources.items():
                historical = resources.get("historical_tasks", [])
                metrics = resources.get("performance_metrics", {})
                
                # Build simplified edge record
                edge_record = {
                    "edge_id": edge_id,
                    "location": resources.get("location", "Unknown"),
                    "specs": {
                        "cpu_cores": resources["cpu_total"],
                        "ram_gb": resources["ram_total"],
                        "bandwidth_mbps": resources["bandwidth_total"]
                    },
                    "current_load": {
                        "cpu_pct": round((1 - resources["cpu_available"] / resources["cpu_total"]) * 100, 2),
                        "ram_pct": round((1 - resources["ram_available"] / resources["ram_total"]) * 100, 2),
                        "bandwidth_pct": round((1 - resources["bandwidth_available"] / resources["bandwidth_total"]) * 100, 2),
                        "status": resources.get("status", "unknown")
                    },
                    "performance": {
                        "total_tasks": len(historical),
                        "success_rate": metrics.get("overall_success_rate", 0),
                        "avg_completion_time": metrics.get("avg_completion_time", 0),
                        "completed": metrics.get("total_tasks_completed", 0),
                        "failed": metrics.get("total_tasks_failed", 0)
                    },
                    "expertise": self._calculate_category_expertise(historical),
                    "recent_tasks": [
                        {
                            "task_id": t["task_id"],
                            "category": t.get("category", "unknown"),
                            "title": t.get("description", ""),
                            "success": t.get("success", False),
                            "time_sec": t.get("completion_time", 0)
                        }
                        for t in historical[-5:]  # Keep last 5 tasks
                    ]
                }
                edges_data["edges"].append(edge_record)

            os.makedirs(os.path.dirname(self.edges_json_path), exist_ok=True)
            with open(self.edges_json_path, 'w', encoding='utf-8') as f:
                json.dump(edges_data, f, indent=2)

        except Exception as e:
            print(f"❌ Error saving edges data to JSON: {e}")

    # ------------------ CATEGORY EXPERTISE CALCULATION ------------------
    def _calculate_category_expertise(self, historical_tasks):
        """Calculate edge's expertise in different task categories"""
        category_stats = defaultdict(lambda: {"count": 0, "success": 0, "avg_time": 0})
        
        for task in historical_tasks:
            category = task.get("category", "unknown")
            category_stats[category]["count"] += 1
            if task.get("success", False):
                category_stats[category]["success"] += 1
            category_stats[category]["avg_time"] += task.get("completion_time", 0)
        
        expertise = {}
        for category, stats in category_stats.items():
            if stats["count"] > 0:
                expertise[category] = {
                    "total_tasks": stats["count"],
                    "success_rate": round(stats["success"] / stats["count"] * 100, 2),
                    "avg_completion_time": round(stats["avg_time"] / stats["count"], 2),
                    "description": TASK_CATEGORIES.get(category, {}).get("description", "Unknown task type")
                }
        
        return expertise

    # ------------------ EDGE RESOURCES ------------------
    def handle_edge_resources(self, msg):
        payload = json.loads(msg.payload.decode())
        edge_id = payload["edge_id"]

        if edge_id not in self.edges_resources:
            payload["historical_tasks"] = []
            payload["performance_metrics"] = {
                "total_tasks_completed": 0,
                "total_tasks_failed": 0,
                "overall_success_rate": 0.0,
                "avg_resource_utilization": 0.0,
                "avg_completion_time": 0.0,
                "uptime_percentage": 100.0,
                "last_updated": time.time()
            }
        else:
            # PRESERVE historical data when updating resources
            payload["historical_tasks"] = self.edges_resources[edge_id].get("historical_tasks", [])
            payload["performance_metrics"] = self.edges_resources[edge_id].get("performance_metrics", {})

        self.edges_resources[edge_id] = payload
        # NOTE: save_edges_to_json() is only called when tasks are assigned/completed
        # NOT on every resource update to avoid excessive file writes

        timestamp = datetime.fromtimestamp(payload["timestamp"]).strftime('%H:%M:%S')
        cpu_util = (1 - payload['cpu_available'] / payload['cpu_total']) * 100
        ram_util = (1 - payload['ram_available'] / payload['ram_total']) * 100
        bw_util = (1 - payload['bandwidth_available'] / payload['bandwidth_total']) * 100
        
        print(f"📊 [{timestamp}] {edge_id} Resources Update:")
        print(f"   CPU:       {payload['cpu_available']:>6.2f} / {payload['cpu_total']:>2} cores "
              f"({cpu_util:>5.1f}% utilized)")
        print(f"   RAM:       {payload['ram_available']:>6.2f} / {payload['ram_total']:>2} GB    "
              f"({ram_util:>5.1f}% utilized)")
        print(f"   Bandwidth: {payload['bandwidth_available']:>6.0f} / {payload['bandwidth_total']:>4} Mbps "
              f"({bw_util:>5.1f}% utilized)")
        print(f"   Charge:    {payload['charge']:>6.2f}%")
        if payload.get('tasks_assigned'):
            print(f"   Tasks:     {', '.join(payload['tasks_assigned'])}")

    # ------------------ TASK STATUS ------------------
    def handle_task_status(self, msg):
        payload = json.loads(msg.payload.decode())
        task_id = payload["task_id"]
        edge_id = payload["edge_id"]
        status = payload["status"]

        self.task_statuses[task_id] = payload

        # Update edges_collected_data.json when:
        # 1. Task is assigned (status = "running" for new task on edge)
        # 2. Task completes or fails
        should_save = False

        # When task is assigned to an edge
        if status == "running":
            # Check if this is a new task assignment (not already in historical)
            if edge_id in self.edges_resources:
                existing_task_ids = [
                    t["task_id"] for t in self.edges_resources[edge_id].get("historical_tasks", [])
                ]
                if task_id not in existing_task_ids:
                    should_save = True
                    print(f"🎯 Task {task_id} assigned to {edge_id}")

        # When task is completed or failed
        if status in ["completed", "failed"]:
            # Ensure edge exists in edges_resources (initialize if needed)
            if edge_id not in self.edges_resources:
                self.edges_resources[edge_id] = {
                    "edge_id": edge_id,
                    "cpu_total": 0, "cpu_available": 0,
                    "ram_total": 0, "ram_available": 0,
                    "bandwidth_total": 0, "bandwidth_available": 0,
                    "charge": 0, "status": "unknown",
                    "historical_tasks": [],
                    "performance_metrics": {
                        "total_tasks_completed": 0, "total_tasks_failed": 0,
                        "overall_success_rate": 0.0, "avg_resource_utilization": 0.0,
                        "avg_completion_time": 0.0, "uptime_percentage": 100.0,
                        "last_updated": time.time()
                    },
                    "timestamp": time.time()
                }
            
            if edge_id in self.edges_resources:
                edge = self.edges_resources[edge_id]
                
                # Get task metadata/info from payload (now includes description and category)
                task_info = {
                    "task_id": task_id,
                    "category": payload.get("category", "unknown"),
                    "description": payload.get("description", "No description"),
                    "priority": payload.get("priority", "normal"),
                    "resources_requested": payload.get("resources_requested", {}),
                    "resources_used": payload.get("resources_used", {}),
                    "success": status == "completed",
                    "status": status,
                    "completion_time": payload.get("completion_time", 0),
                    "error_message": payload.get("error_message", None),
                    "timestamp": payload["timestamp"],
                    "timestamp_readable": datetime.fromtimestamp(payload["timestamp"]).isoformat()
                }

                edge.setdefault("historical_tasks", []).append(task_info)

                print(f"{'✅' if task_info['success'] else '❌'} Task {task_id} {status} on {edge_id}")
                print(f"   Category: {task_info['category']}")
                print(f"   Description: {task_info['description']}")
                print(f"   Time: {task_info['completion_time']:.2f}s")
                print(f"   Total tasks in history: {len(edge['historical_tasks'])}\n")

                self._update_performance_metrics(edge)
                should_save = True

        timestamp = datetime.fromtimestamp(payload["timestamp"]).strftime('%H:%M:%S')
        print(f"📋 [{timestamp}] Task {task_id}: {status} on {edge_id}\n")
        
        # Save only when needed (task assigned or completed)
        if should_save:
            self.save_edges_to_json()


    # ------------------ PERFORMANCE METRICS ------------------
    def _update_performance_metrics(self, edge):
        """Calculate comprehensive performance metrics"""
        historical_tasks = edge.get("historical_tasks", [])
        if not historical_tasks:
            return

        total_tasks = len(historical_tasks)
        success_count = sum(1 for task in historical_tasks if task.get("success", False))
        failed_count = total_tasks - success_count
        
        avg_success_rate = (success_count / total_tasks * 100) if total_tasks > 0 else 0
        
        avg_completion_time = (
            sum(task.get("completion_time", 0) for task in historical_tasks if task.get("success", False))
            / success_count
            if success_count > 0 else 0
        )

        # Calculate resource utilization trends
        cpu_util = (1 - edge.get("cpu_available", 0) / edge.get("cpu_total", 1)) * 100
        ram_util = (1 - edge.get("ram_available", 0) / edge.get("ram_total", 1)) * 100
        bw_util = (1 - edge.get("bandwidth_available", 0) / edge.get("bandwidth_total", 1)) * 100
        avg_resource_util = (cpu_util + ram_util + bw_util) / 3

        # Category-wise breakdown
        category_performance = defaultdict(lambda: {"count": 0, "success": 0})
        for task in historical_tasks:
            cat = task.get("category", "unknown")
            category_performance[cat]["count"] += 1
            if task.get("success", False):
                category_performance[cat]["success"] += 1

        category_success_rates = {
            cat: round(stats["success"] / stats["count"] * 100, 2)
            for cat, stats in category_performance.items()
        }

        edge["performance_metrics"] = {
            "total_tasks_completed": success_count,
            "total_tasks_failed": failed_count,
            "overall_success_rate": round(avg_success_rate, 2),
            "avg_resource_utilization": round(avg_resource_util, 2),
            "avg_completion_time": round(avg_completion_time, 2),
            "category_success_rates": category_success_rates,
            "uptime_percentage": 100.0,  # This would need real monitoring
            "last_updated": time.time()
        }

    # ------------------ AUTO-APPEND ASSIGNED TASKS (FOR DEMO) ------------------
    def add_assigned_task_to_history(self, edge_id, task_id, resources_requested, 
                                     category="unknown", description="Demo task"):
        """Automatically add assigned task to historical_tasks (for simulation/demo)"""
        if edge_id not in self.edges_resources:
            print(f"⚠️ Edge {edge_id} not found!")
            return

        # Simulate task completion
        completion_time = random.uniform(1.0, 5.0)
        success = random.random() > 0.1  # 90% success rate for demo
        
        task_info = {
            "task_id": task_id,
            "category": category,
            "description": description,
            "priority": "normal",
            "resources_requested": resources_requested,
            "resources_used": resources_requested,
            "success": success,
            "status": "completed" if success else "failed",
            "completion_time": completion_time,
            "error_message": None if success else "Simulated failure",
            "timestamp": time.time(),
            "timestamp_readable": datetime.now().isoformat()
        }

        edge = self.edges_resources[edge_id]
        edge.setdefault("historical_tasks", []).append(task_info)

        print(f"📝 Auto-added task {task_id} ({category}) to {edge_id}")
        print(f"   Status: {'✅ Success' if success else '❌ Failed'}")
        
        self._update_performance_metrics(edge)
        self.save_edges_to_json()

    # ------------------ DISPLAY ------------------
    def display_all_edges(self):
        if not self.edges_resources:
            print("\n⚠️  No edges data received yet...")
            return

        print("\n" + "="*80)
        print("📋 COMPREHENSIVE EDGE SUMMARY")
        print("="*80)

        for edge_id in sorted(self.edges_resources.keys()):
            resources = self.edges_resources[edge_id]
            timestamp = datetime.fromtimestamp(resources["timestamp"]).strftime('%H:%M:%S')
            
            cpu_util = (1 - resources['cpu_available'] / resources['cpu_total']) * 100
            ram_util = (1 - resources['ram_available'] / resources['ram_total']) * 100
            bw_util = (1 - resources['bandwidth_available'] / resources['bandwidth_total']) * 100

            print(f"\n{'='*80}")
            print(f"🖥️  {edge_id} - {resources.get('location', 'Unknown')} (Updated: {timestamp})")
            print(f"{'='*80}")
            
            print(f"  📊 Resources:")
            print(f"     CPU:       {resources['cpu_available']:>6.2f}/{resources['cpu_total']:>2} cores  "
                  f"({cpu_util:.1f}% utilized)")
            print(f"     RAM:       {resources['ram_available']:>6.2f}/{resources['ram_total']:>2} GB     "
                  f"({ram_util:.1f}% utilized)")
            print(f"     Bandwidth: {resources['bandwidth_available']:>6.0f}/{resources['bandwidth_total']:>4} Mbps  "
                  f"({bw_util:.1f}% utilized)")
            print(f"     Charge:    {resources['charge']:>6.2f}%")
            print(f"     Status:    {resources.get('status', 'unknown')}")

            if resources.get('tasks_assigned'):
                print(f"  📝 Current Tasks: {', '.join(resources['tasks_assigned'])}")
            else:
                print(f"  📝 Current Tasks: None")

            metrics = resources.get("performance_metrics", {})
            if metrics and metrics.get("total_tasks_completed", 0) > 0:
                print(f"\n  📈 Performance Metrics:")
                print(f"     Success Rate:      {metrics.get('overall_success_rate', 0):.2f}%")
                print(f"     Tasks Completed:   {metrics.get('total_tasks_completed', 0)}")
                print(f"     Tasks Failed:      {metrics.get('total_tasks_failed', 0)}")
                print(f"     Avg Completion:    {metrics.get('avg_completion_time', 0):.2f}s")
                print(f"     Resource Util:     {metrics.get('avg_resource_utilization', 0):.2f}%")
                
                if metrics.get("category_success_rates"):
                    print(f"\n  🎯 Category Expertise:")
                    for cat, rate in metrics["category_success_rates"].items():
                        print(f"     {cat:20s}: {rate:>6.2f}% success")
            
            hist_tasks = resources.get("historical_tasks", [])
            if hist_tasks:
                print(f"\n  📚 Recent Historical Tasks (last 3):")
                for task in hist_tasks[-3:]:
                    status_icon = "✅" if task.get("success") else "❌"
                    print(f"     {status_icon} {task['task_id']} - {task.get('category', 'unknown')} "
                          f"({task.get('completion_time', 0):.2f}s)")

        print("="*80)
        
        if self.task_statuses:
            print("\n📋 ACTIVE TASK STATUSES:")
            print("-"*80)
            for task_id, status_info in list(self.task_statuses.items())[-10:]:
                print(f"  {task_id}: {status_info['status']} on {status_info['edge_id']}")
            print("-"*80)

    # ------------------ START ------------------
    def start(self):
        print("\n" + "="*70)
        print("🚀 Starting Enhanced Edge Server Subscriber with Historical Tracking...")
        print("="*70 + "\n")

        try:
            self.client.connect(self.broker, self.port, MQTT_KEEPALIVE)
            self.client.loop_start()
            print("⏳ Waiting for edges data...")
            print("Press Ctrl+C to stop\n")

            summary_interval = 15
            last_summary = time.time()

            while True:
                time.sleep(1)
                if time.time() - last_summary >= summary_interval:
                    self.display_all_edges()
                    last_summary = time.time()

        except KeyboardInterrupt:
            print("\n🛑 Edge Server Subscriber stopped")
            self.client.loop_stop()
            self.client.disconnect()
        except Exception as e:
            print(f"❌ Error: {e}")
            self.client.loop_stop()
            self.client.disconnect()


if __name__ == "__main__":
    subscriber = EdgeSubscriber()
    subscriber.start()