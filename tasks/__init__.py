"""
Package `tasks` initialisation — éviter d'importer les sous-modules
ici pour prévenir les importations circulaires lorsque les modules
sont exécutés directement (ex: `python tasks/task_manager.py`).
"""

__all__ = []