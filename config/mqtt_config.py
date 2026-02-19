"""
Configuration MQTT pour le système Edge Computing
"""

# Configuration du Broker MQTT
MQTT_BROKER = "localhost"
MQTT_PORT = 1883
MQTT_KEEPALIVE = 60

# Topics MQTT
TOPIC_EDGE_RESOURCES = "edge/{edge_id}/resources"  # Format: edge/E1/resources
TOPIC_EDGE_STATUS = "edge/{edge_id}/status"
TOPIC_TASK_ASSIGNMENT = "edge/{edge_id}/task"
TOPIC_TASK_STATUS = "task/{task_id}/status"
TOPIC_ALL_EDGES = "edge/+/resources"

# QoS (Quality of Service)
QOS_LEVEL = 1  # 0 = At most once, 1 = At least once, 2 = Exactly once

# Paramètres des edges
EDGE_PUBLISH_INTERVAL = 10  # Publish and update resources every 10 seconds
EDGE_UPDATE_VARIANCE = 0.1  # Variance pour la simulation de changement de ressources

# Paramètres du système
MAX_RETRIES = 3
RETRY_DELAY = 2  # Secondes

# Logging
LOG_FILE = "logs/system.log"
LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR, CRITICAL