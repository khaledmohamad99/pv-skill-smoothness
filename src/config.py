"""Paths. Set the environment variable SOLAR_WORK to the folder that holds the downloaded data and the outputs."""
import os
SRC=os.path.join(os.path.dirname(os.path.abspath(__file__)),'')
W=os.path.join(os.environ.get('SOLAR_WORK',os.path.join(SRC,'..','work')),''); os.makedirs(W,exist_ok=True)
