# Coursework 2 Ai for SD

**Original Paper** 
https://www.sciencedirect.com/science/article/pii/S0303243422000113
### Amazon 1  - https://zenodo.org/record/3233081
### Amazon 2 (Atlantic Datasets) - https://zenodo.org/record/4498086#.YMh3GfKSmCU

### Obtaining Pre-Processed Data
pip -r requirements.txt to install libraries.
'preprocess-4band-amazon-data.py' to pre-process 4-band Amazon data.
'preprocess-4band-atlantic-forest-data.py' to pre-process 4-band Atlantic Forest data.
'preprocess-rgb-data.py' to pre-process RGB Amazon data.

To test whether Attention U-Net generalises beyond tropical forests, I adapted it to LandCover.ai, an open aerial imagery dataset collected over Poland: https://landcover.ai.linuxpolska.com/
'preprocess_landcover.py'  converts the raw LandCover.ai tiles into a format suitable for training
'landcover_experiment.ipynb' the main file where i retrained the model
