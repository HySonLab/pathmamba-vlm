"""
Token constants shared across HistoVLM model and data pipeline.
"""
IMAGE_TOKEN_INDEX = -200   # sentinel value inserted into input_ids at <image> positions
IGNORE_INDEX = -100        # label mask (standard HuggingFace convention)
IMAGE_TOKEN = "<image>"    # literal token string in conversation templates
