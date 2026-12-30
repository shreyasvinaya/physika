from setuptools import setup, find_namespace_packages

setup(
    name="physika",
    version="0.1.0",
    url="https://github.com/deepforestsci/physika",
    license='MIT',
    python_requires=">=3.9",
    install_requires=["torch", "ply", "numpy", "matplotlib", "sympy"],
    packages=find_namespace_packages(include=["physika", "physika.*"]),
    package_data={"physika": ["std/*.phyk", "patch_data/*.patch"]},
    project_urls={
        'Source': 'https://github.com/deepforestsci/physika',
    },
    entry_points={
        "console_scripts": [
            "physika=physika.execute:main",
            "physika-patch=physika.patches:main",
        ],
    },
    extras_require={
        "dev": ["pytest>=7", "yapf", "toml", "mypy", "flake8"],
    },
)
