#!/usr/bin/env python3
"""
PFA TACHE 1 - Edge Computing Demo with RAG v3.0
Show edges → Initialize RAG → Pick random task → LLM scheduling with semantic retrieval
"""

import sys
import os
import json
import time
import threading
import random
import traceback
from datetime import datetime
import paho.mqtt.client as mqtt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.mqtt_config import MQTT_BROKER, MQTT_PORT, MQTT_KEEPALIVE
from config.mqtt_config import TOPIC_EDGE_RESOURCES, TOPIC_TASK_ASSIGNMENT, QOS_LEVEL
from edge_server.task_scheduler import TaskScheduler

# NEW: RAG v3.0 imports
from rag.embedder import EdgeEmbedder
from rag.vector_store import VectorStore
from rag.indexer import EdgeHistoryIndexer
from rag.retriever import SemanticRetriever
from edge_server.llm_client import GroqLLMClient

class DemoEdgeSystem:
    def __init__(self, use_llm=True, use_rag=True):
        self.use_llm = use_llm
        self.use_rag = use_rag
        self.algorithm = "llm" if use_llm else "best_fit"
        self.edges_resources = {}
        self.all_edges_data = []  # ← ADD THIS for prefiltering
        self.mqtt_client = None
        self.scheduler = TaskScheduler(algorithm=self.algorithm)
        
        # NEW: RAG v3.0 components
        self.embedder = None
        self.vector_store = None
        self.indexer = None
        self.retriever = None
        self.llm_client = None
        
        # Load geographic data for prefiltering
        self._load_edges_data()
        
        # NEW: Initialize RAG system if enabled
        if self.use_rag:
            self._initialize_rag_system()
    
    def _load_edges_data(self):
        """Load edges geographic data from JSON file for prefiltering."""
        try:
            with open("data/edges_data.json", "r", encoding='utf-8-sig') as f:
                data = json.load(f)
                # Extract the edges list
                self.all_edges_data = data.get("edges", [])
                print(f"✓ Loaded {len(self.all_edges_data)} edges with geographic data for prefiltering")
        except FileNotFoundError:
            print("⚠️ Warning: edges_data.json not found - prefiltering will not work")
            self.all_edges_data = []
    
    def _initialize_rag_system(self):
        """Initialize RAG v3.0 system with embeddings, vector store, and retriever."""
        print("\n" + "="*70)
        print("🧠 Initializing RAG v3.0 System (Semantic Retrieval)")
        print("="*70)
        
        try:
            # Step 1: Initialize embedder
            print("\n1️⃣  Initializing EdgeEmbedder...")
            self.embedder = EdgeEmbedder(model_name="all-MiniLM-L6-v2")
            
            # Step 2: Initialize vector store
            print("\n2️⃣  Initializing VectorStore (FAISS)...")
            self.vector_store = VectorStore(dimension=384, index_type="FLAT")
            
            # Step 3: Initialize indexer and build index from edges_collected_data.json
            print("\n3️⃣  Building FAISS index from edges_collected_data.json...")
            self.indexer = EdgeHistoryIndexer(self.embedder, self.vector_store)
            self.indexer.index_all_edges()  # Load data, create chunks, embed, build index, save to disk
            
            # Step 4: Initialize retriever for hybrid search
            print("\n4️⃣  Initializing SemanticRetriever (Hybrid Search)...")
            self.retriever = SemanticRetriever(self.embedder, self.vector_store)
            
            # Step 5: Initialize LLM client with retriever
            print("\n5️⃣  Initializing GroqLLMClient with Semantic Retriever...")
            self.llm_client = GroqLLMClient(retriever=self.retriever)
            
            # Update scheduler with RAG-aware LLM client
            self.scheduler.llm_client = self.llm_client
            
            print("\n" + "="*70)
            print("✅ RAG v3.0 SYSTEM READY!")
            print("   ✨ Semantic retrieval enabled")
            print(f"   📊 Vector index: {self.vector_store.get_vector_count()} vectors")
            print(f"   🧠 Embedding model: all-MiniLM-L6-v2 (384 dims)")
            print(f"   🎯 Retriever: Hybrid search (semantic + hard filters)")
            print("="*70 + "\n")
            
        except Exception as e:
            print(f"\n❌ ERROR initializing RAG system:")
            print(f"   {str(e)}")
            print(f"\n📋 Full traceback:")
            traceback.print_exc()
            print(f"\n   Falling back to traditional LLM scheduling (without semantic retrieval)")
            self.use_rag = False
            # Create basic LLM client without retriever
            self.llm_client = GroqLLMClient(retriever=None)
            self.scheduler.llm_client = self.llm_client

    # ---------------- MQTT ----------------
    def _on_mqtt_connect(self, client, userdata, flags, rc):
        if rc == 0:
            client.subscribe("edge/+/resources")
            print("✅ Subscribed to edge resources")
        else:
            print(f"❌ MQTT connection failed with code: {rc}")

    def _on_mqtt_message(self, client, userdata, msg):
        payload = json.loads(msg.payload.decode())
        edge_id = payload["edge_id"]
        self.edges_resources[edge_id] = payload
        timestamp = datetime.fromtimestamp(payload["timestamp"]).strftime('%H:%M:%S')
        print(f"[{timestamp}] {edge_id}: CPU={payload['cpu_available']:.1f}/{payload['cpu_total']}, "
              f"RAM={payload['ram_available']:.1f}/{payload['ram_total']}, "
              f"Charge={payload['charge']:.1f}%")

    def start_mqtt(self):
        self.mqtt_client = mqtt.Client("DemoEdgeSystem")
        self.mqtt_client.on_connect = self._on_mqtt_connect
        self.mqtt_client.on_message = self._on_mqtt_message
        self.mqtt_client.connect(MQTT_BROKER, MQTT_PORT, MQTT_KEEPALIVE)
        threading.Thread(target=self.mqtt_client.loop_start, daemon=True).start()

    # ---------------- EDGE WAIT ----------------
    def wait_for_edges(self, wait_seconds=5):
        print(f"\n⏳ Waiting {wait_seconds} seconds to collect edge updates...\n")
        time.sleep(wait_seconds)
        if not self.edges_resources:
            print("⚠️ No edges detected. Make sure edges are running!")
        else:
            print(f"✅ {len(self.edges_resources)} edges connected: {list(self.edges_resources.keys())}\n")

    # ---------------- PICK TASK ----------------
    def pick_random_task(self, tasks_json_path="data/tasks_data.json"):
        with open(tasks_json_path, "r", encoding='utf-8-sig') as f:
            data = json.load(f)
        tasks_list = data["tasks"]
        task = random.choice(tasks_list)
        
        print("🎯 Random task selected:")
        print(f"  ID: {task['task_id']}")
        print(f"  Category: {task['category']}")
        print(f"  Description: {task['description']}")
        print(f"  CPU: {task['cpu_required']}, RAM: {task['ram_required']}, BW: {task['bandwidth_required']}")
        return task


    # ---------------- ASSIGN TASK ----------------
    def assign_task(self, task):
        best_edge = self.scheduler.find_best_edge(task, self.edges_resources, {}, self.all_edges_data)
        if not best_edge:
            print("⚠️ No suitable edge found!")
            return

        # Publish task assignment to edge
        topic = TOPIC_TASK_ASSIGNMENT.format(edge_id=best_edge)
        payload = json.dumps(task)
        self.mqtt_client.publish(topic, payload, qos=QOS_LEVEL)
        print(f"\n✅ Task {task['task_id']} assigned to {best_edge}\n")

        # Simulate task completion and update subscriber historical_tasks
        self.publish_task_status(task, best_edge)

    # ---------------- SIMULATE TASK STATUS ----------------
    def publish_task_status(self, task, edge_id):
        """Simulate task completion and publish a status message"""
        status_payload = {
            "task_id": task["task_id"],
            "edge_id": edge_id,
            "status": "completed",
            "description": task.get("description", "Task"),
            "category": task.get("category", "unknown"),
            "priority": task.get("priority", "normal"),
            "resources_requested": {
                "cpu": task["cpu_required"],
                "ram": task["ram_required"],
                "bandwidth": task["bandwidth_required"]
            },
            "resources_used": {
                "cpu": task["cpu_required"],  # demo assumes exact usage
                "ram": task["ram_required"],
                "bandwidth": task["bandwidth_required"]
            },
            "completion_time": round(random.uniform(1.0, 5.0), 2),
            "timestamp": time.time()
        }

        topic = f"task/{task['task_id']}/status"
        self.mqtt_client.publish(topic, json.dumps(status_payload), qos=QOS_LEVEL)
        print(f"📝 Simulated completion message sent for {task['task_id']} to {edge_id}")

# ---------------- MAIN ----------------
def main():
    print("\n" + "="*70)
    print("🎯 PFA TACHE 1 - Edge Computing Demo")
    print("    Show edges → Pick random task → LLM scheduling → Historical data demo")
    print("="*70)

    system = DemoEdgeSystem(use_llm=True)
    system.start_mqtt()
    system.wait_for_edges(wait_seconds=5)

    # Pick and assign task
    task = system.pick_random_task()
    system.assign_task(task)

    # Wait for MQTT message to propagate to subscriber
    print("\n⏳ Waiting for task status to be processed...\n")
    time.sleep(2)

    print("\n✅ Demo finished. Historical tasks should now appear in subscriber JSON.")

if __name__ == "__main__":
    main()
