from setuptools import setup, find_namespace_packages

setup(
    name="semantic_analyzer",
    version="0.1.0",
    packages=find_namespace_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "loguru",
        "pydantic",
        "PyYAML"
    ]
) 