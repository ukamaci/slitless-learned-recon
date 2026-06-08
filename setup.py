from setuptools import setup, find_packages

setup(
    name='ssrecon',
    version="1",
    packages=find_packages(include=['ssrecon', 'ssrecon.*']),
    package_data={'ssrecon': ['templates/*.h5']},
    include_package_data=True,
    author="Ulas Kamaci",
    author_email="kamaci.ulas@gmail.com",
    description="Code accompanying 'Solar Slitless Spectroscopy with Learned Reconstruction'",
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',
    license="GPLv3",
    keywords="slitless spectral imaging reconstruction solar physics",
    url="https://github.com/ukamaci/slitless-learned-recon",
    install_requires=[
        "numpy",
        "scipy",
        "torch",
        "scikit-image",
        "matplotlib",
        "seaborn",
        "scienceplots",
        "joblib",
        "tqdm",
        "eispac",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: GNU General Public License v3 (GPLv3)",
    ]
)
