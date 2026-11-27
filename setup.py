from setuptools import setup, find_packages

# Read the contents of README.md for the long description
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="FROSTSim",
    version="0.0.0",  # Adjust version as needed
    author="Rohan Kumar",
    author_email="rohankumarprasad@yahoo.com",
    description="A Python library for simulating lightcurves of a spotted, rotating and flaring star.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/vaammpyy/FROSTSim.git",
    packages=find_packages(),  # Automatically finds sub-packages with __init__.py files
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires="==3.11.*",  # Requires Python 3.11
    install_requires=[
        "numpy",
        "matplotlib",
        "scipy",
        "astropy"
    ],
)