from setuptools import setup, find_packages

setup(
    name="duetppr",
    version="0.1.0",
    description="Cross-Graph Entity Linking + Joint Personalized PageRank for session-personalized RAG",
    author="TreeEast1",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.9",
    install_requires=["numpy>=1.24", "python-igraph>=0.11"],
    extras_require={"full": ["sentence-transformers>=2.5", "openai>=1.30"]},
)
