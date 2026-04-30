"""DuetPPR — Cross-Graph Entity Linking + Joint Personalized PageRank for
session-personalized RAG."""
from .config import DuetPPRConfig
from .main_graph import MainGraph, build_main_graph
from .small_graph import SmallGraph
from .linker import EntityLinker, LinkResult
from .joint_ppr import joint_personalized_pagerank
from .session_rag import DuetPPR

__version__ = "0.1.0"
__all__ = [
    "DuetPPR", "DuetPPRConfig",
    "MainGraph", "build_main_graph",
    "SmallGraph",
    "EntityLinker", "LinkResult",
    "joint_personalized_pagerank",
]
