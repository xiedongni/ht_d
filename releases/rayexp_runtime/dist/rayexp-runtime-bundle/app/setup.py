"""
Hydra + Ray RL Framework 安装脚本
"""

from setuptools import find_packages, setup

setup(
    name="hydra_ray_rl",
    version="1.0.0",
    description="Hydra + Ray RL Framework",
    author="Hydra + Ray RL Framework",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "hydra-core>=1.3.0",
        "ray[rllib]>=2.54.1",
        "dm-tree>=0.1.8",
        "omegaconf>=2.3.0",
        "networkx>=3.0",
        "stable-baselines3>=2.0.0",
        "gymnasium>=0.29.0",
        "fastapi>=0.110.0",
        "uvicorn>=0.30.0",
        "python-multipart>=0.0.9",
        "requests>=2.32.0",
        "httpx>=0.27.0",
        "redis>=5.0.0",
        "boto3>=1.42.84",
        "botocore>=1.42.84",
    ],
    python_requires=">=3.8",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    keywords="reinforcement-learning, ray, hydra, parallel-computing",
    project_urls={
        "Source": "https://github.com/example/hydra-ray-rl",
    },
)
