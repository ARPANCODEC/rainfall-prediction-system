"""
Setup file for Rainfall Prediction Project
"""

try:
    from setuptools import setup, find_packages
except ImportError:
    print("setuptools not found. Installing...")
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "setuptools"])
    from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="rainfall-prediction-system",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="A machine learning application to predict rainfall",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/rainfall-prediction-system",
    packages=find_packages(where=".", include=["app", "src", "tests"]),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "rainfall-predict=run_app:main",
        ],
    },
    include_package_data=True,
    package_data={
        "app": ["static/css/*.css"],
    },
)