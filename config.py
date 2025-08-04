"""
Configuration file for ANPR application.
Contains all configurable parameters and settings.
"""

import os
from pathlib import Path

class Config:
    """Base configuration class."""
    
    # Flask Configuration
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'
    DEBUG = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'
    
    # File Upload Configuration
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}
    
    # Directory Configuration
    BASE_DIR = Path(__file__).parent
    UPLOAD_FOLDER = BASE_DIR / 'static' / 'upload'
    PREDICT_FOLDER = BASE_DIR / 'static' / 'predict'
    ROI_FOLDER = BASE_DIR / 'static' / 'roi'
    
    # Model Configuration
    MODEL_PATH = BASE_DIR / 'static' / 'models' / 'best.onnx'
    
    # YOLO Configuration
    INPUT_WIDTH = 640
    INPUT_HEIGHT = 640
    CONFIDENCE_THRESHOLD = 0.4
    CLASS_SCORE_THRESHOLD = 0.25
    NMS_THRESHOLD = 0.45
    
    # OCR Configuration
    TESSERACT_CONFIG = '--psm 6'  # Page segmentation mode
    
    # Logging Configuration
    LOG_LEVEL = os.environ.get('LOG_LEVEL', 'INFO')
    LOG_FILE = BASE_DIR / 'logs' / 'anpr.log'

class DevelopmentConfig(Config):
    """Development configuration."""
    DEBUG = True

class ProductionConfig(Config):
    """Production configuration."""
    DEBUG = False
    SECRET_KEY = os.environ.get('SECRET_KEY')
    
    # Enhanced security for production
    SESSION_COOKIE_SECURE = True
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = 'Lax'

class TestingConfig(Config):
    """Testing configuration."""
    TESTING = True
    DEBUG = True

# Configuration dictionary
config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}