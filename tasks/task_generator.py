import random
import json
import os
from datetime import datetime


class TaskGenerator:
    """
    Générateur de tâches pour le système Edge Computing
    """

    def __init__(self):
        self.task_counter = 0
        self.task_types = [
            "Image processing",
            "Video transcoding",
            "Data analysis",
            "Machine learning inference",
            "Database query optimization",
            "Real-time data processing",
            "IoT data aggregation",
            "Stream processing",
        ]

    def generate_task(self, task_id=None, priority=None):
        """
        Générer une tâche aléatoire

        Args:
            task_id: ID personnalisé (optionnel)
            priority: Priorité personnalisée (optionnel)

        Returns:
            Dictionnaire représentant une tâche
        """
        if task_id is None:
            task_id = f"T{self.task_counter}"
            self.task_counter += 1

        if priority is None:
            priority = random.choice(["low", "medium", "high"])

        # Générer des besoins en ressources en fonction de la priorité
        if priority == "high":
            cpu = round(random.uniform(3.0, 6.0), 2)
            ram = round(random.uniform(6.0, 12.0), 2)
            bandwidth = random.randint(150, 300)
            duration = random.randint(400, 800)
        elif priority == "medium":
            cpu = round(random.uniform(1.5, 3.5), 2)
            ram = round(random.uniform(3.0, 7.0), 2)
            bandwidth = random.randint(80, 180)
            duration = random.randint(200, 500)
        else:  # low
            cpu = round(random.uniform(0.5, 2.0), 2)
            ram = round(random.uniform(1.0, 4.0), 2)
            bandwidth = random.randint(50, 120)
            duration = random.randint(100, 300)

        task = {
            "task_id": task_id,
            "cpu_required": cpu,
            "ram_required": ram,
            "bandwidth_required": bandwidth,
            "priority": priority,
            "status": "pending",
            "assigned_edge": None,
            "created_at": datetime.now().isoformat(),
            "estimated_duration": duration,
            "description": random.choice(self.task_types),
        }

        return task

    def generate_multiple_tasks(self, count):
        """
        Générer plusieurs tâches

        Args:
            count: Nombre de tâches à générer

        Returns:
            Liste de tâches
        """
        tasks = []
        for i in range(count):
            task = self.generate_task()
            tasks.append(task)

        return tasks

    def load_tasks_from_file(self, filepath="data/tasks_data.json"):
        """
        Charger des tâches depuis un fichier JSON (utilise format dataset: "intentions")

        Args:
            filepath: Chemin vers le fichier JSON

        Returns:
            Liste de tâches
        """
        try:
            # Construire le chemin absolu
            if not os.path.isabs(filepath):
                base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                filepath = os.path.join(base_path, filepath)

            with open(filepath, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
                # Read from "tasks" list in new format
                tasks_list = data.get("tasks", [])
                
                # Convert to internal format (add missing fields if needed)
                tasks = []
                for task_data in tasks_list:
                    task = {
                        "task_id": task_data.get("task_id", f"T{len(tasks)}"),
                        "category": task_data.get("category", "unknown"),
                        "cpu_required": task_data.get("cpu_required", 1),
                        "ram_required": task_data.get("ram_required", 2),
                        "bandwidth_required": task_data.get("bandwidth_required", 50),
                        "priority": task_data.get("priority", "medium"),
                        "status": "pending",
                        "assigned_edge": None,
                        "description": task_data.get("description", "Task"),
                        "target_region": task_data.get("target_region", "north"),
                        "target_zone": task_data.get("target_zone", "A"),
                        "target_latitude": task_data.get("target_latitude", 36.8),
                        "target_longitude": task_data.get("target_longitude", 10.2)
                    }
                    tasks.append(task)

                # Mettre à jour le compteur
                if tasks:
                    max_id = max(
                        [int(t["task_id"][1:]) for t in tasks if t["task_id"].startswith("T")]
                    )
                    self.task_counter = max_id + 1

                print(f"✅ Loaded {len(tasks)} tasks from {filepath}")
                return tasks

        except FileNotFoundError:
            print(f"⚠️  File not found: {filepath}")
            return []
        except Exception as e:
            print(f"❌ Error loading tasks: {e}")
            return []

    def save_tasks_to_file(self, tasks, filepath="data/tasks_data.json"):
        """
        Sauvegarder des tâches dans un fichier JSON

        Args:
            tasks: Liste de tâches
            filepath: Chemin vers le fichier JSON
        """
        try:
            # Construire le chemin absolu
            if not os.path.isabs(filepath):
                base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                filepath = os.path.join(base_path, filepath)

            data = {"tasks": tasks}

            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)

            print(f"✅ Saved {len(tasks)} tasks to {filepath}")

        except Exception as e:
            print(f"❌ Error saving tasks: {e}")


if __name__ == "__main__":
    # Test du générateur
    generator = TaskGenerator()

    print("Generating 3 random tasks...")
    tasks = generator.generate_multiple_tasks(3)

    for task in tasks:
        print(f"\n{task['task_id']}:")
        print(f"  CPU:       {task['cpu_required']} cores")
        print(f"  RAM:       {task['ram_required']} GB")
        print(f"  Bandwidth: {task['bandwidth_required']} Mbps")
        print(f"  Priority:  {task['priority']}")
        print(f"  Type:      {task['description']}")