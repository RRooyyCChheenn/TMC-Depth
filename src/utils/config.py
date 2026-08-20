def load_config(config_file: str):
    """
    Convenience function to load config as dict, for compatibility with old code.
    """
    return Config(config_file).config
from pathlib import Path
import yaml

class Config:
    def __init__(self, config_file: str):
        self.config_file = Path(config_file)
        self.config = self.load_config()

    def load_config(self):
        with open(self.config_file, 'r') as file:
            return yaml.safe_load(file)

    def get(self, key, default=None):
        return self.config.get(key, default)

    def __getitem__(self, key):
        return self.config[key]

    def __setitem__(self, key, value):
        self.config[key] = value

    def save(self):
        with open(self.config_file, 'w') as file:
            yaml.dump(self.config, file)