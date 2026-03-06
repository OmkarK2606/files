import yaml
import logging
from pathlib import Path
import pandas as pd
import numpy as np

def load_config(config_path="config.yaml"):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_logging(config):
    """Setup logging configuration."""
    logging.basicConfig(
        level=config['logging']['level'],
        format=config['logging']['format'],
        force=True  # ensures consistent logging behavior
    )
    return logging.getLogger(__name__)


def create_directories(config):
    """Create all directories defined in config.yaml."""
    dirs = [
        config['paths']['data_raw'],
        config['paths']['data_processed'],
        config['paths']['models_dir'],   # FIXED
        config['paths']['results'],
        config['paths']['logs']
    ]
    for d in dirs:
        Path(str(d)).mkdir(parents=True, exist_ok=True)


def save_model(model, path, metadata=None):
    """Save model checkpoint with optional metadata."""
    import torch
    
    save_dict = {
        'model_state_dict': model.state_dict()
    }
    if metadata:
        save_dict['metadata'] = metadata

    torch.save(save_dict, path)


def load_model(model, path):
    """Load model and return (model, metadata)."""
    import torch
    
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    return model, checkpoint.get('metadata', {})

