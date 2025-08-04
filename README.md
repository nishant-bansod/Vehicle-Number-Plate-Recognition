# 🚗 ANPR System - Automatic Number Plate Recognition

A robust web-based Automatic Number Plate Recognition system built with Flask, OpenCV, and YOLO deep learning model.

## 🌟 Features

- **Real-time License Plate Detection**: Uses YOLO v8 model for accurate plate detection
- **OCR Text Extraction**: Tesseract-based text recognition
- **Character Segmentation**: Advanced character-level analysis
- **Web Interface**: Clean, responsive Flask web application
- **Security**: Secure file upload with validation and sanitization
- **Performance**: Optimized for production deployment

## 🏗️ Architecture

```
ANPR System
├── Web Layer (Flask)
├── Deep Learning (YOLO + OCR)
├── Character Segmentation
└── File Management
```

## 📋 Requirements

### System Dependencies
- Python 3.8+
- Tesseract OCR
- OpenCV 4.x

### Python Dependencies
See `requirements_minimal.txt` for optimized dependencies.

## 🚀 Quick Start

### 1. Install System Dependencies

**Ubuntu/Debian:**
```bash
sudo apt update
sudo apt install tesseract-ocr
```

**Windows:**
Download from [UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki)

**macOS:**
```bash
brew install tesseract
```

### 2. Install Python Dependencies
```bash
pip install -r requirements_minimal.txt
```

### 3. Run the Application
```bash
python app.py
```

Visit `http://localhost:5000` in your browser.

## 📁 Project Structure

```
anpr2/
├── app.py                  # Flask web application
├── deeplearning.py         # YOLO model & OCR processing
├── seg.py                  # Character segmentation
├── seqmentation.py         # Alternative segmentation
├── config.py               # Configuration management
├── requirements_minimal.txt # Optimized dependencies
├── static/
│   ├── models/            # YOLO model files
│   ├── upload/            # Uploaded images
│   ├── predict/           # Processed results
│   └── roi/               # Extracted regions
└── templates/
    ├── layout.html        # Base template
    └── index.html         # Main interface
```

## 🔧 Configuration

Configuration is managed through `config.py`:

```python
# Environment variables
FLASK_ENV=development  # or production
LOG_LEVEL=INFO
SECRET_KEY=your-secret-key-here
```

## 🔒 Security Features

- ✅ File type validation
- ✅ File size limits (16MB)
- ✅ Secure filename handling
- ✅ Path traversal prevention
- ✅ Input sanitization
- ✅ Error handling & logging

## 🎯 Usage

1. **Upload Image**: Select an image containing license plates
2. **Processing**: System detects plates and extracts text
3. **Results**: View detected plates with confidence scores
4. **Analysis**: Character-level segmentation for accuracy

## 🔍 API Endpoints

| Endpoint | Method | Description |
|----------|---------|-------------|
| `/` | GET | Main interface |
| `/` | POST | Upload & process image |

## 📊 Performance

- **Model**: YOLO v8 (ONNX format)
- **Input Size**: 640x640 pixels
- **Confidence Threshold**: 0.4
- **Processing Time**: ~2-5 seconds per image

## 🐛 Troubleshooting

### Common Issues

1. **Tesseract not found**
   ```bash
   # Add to PATH or specify location
   pytesseract.pytesseract.tesseract_cmd = r'C:\\Program Files\\Tesseract-OCR\\tesseract.exe'
   ```

2. **Model file missing**
   - Ensure `best.onnx` exists in `static/models/`

3. **Permission errors**
   - Check directory permissions for upload/predict/roi folders

### Logging

Logs are written to `logs/anpr.log` and console. Adjust log level in config:

```python
LOG_LEVEL = 'DEBUG'  # DEBUG, INFO, WARNING, ERROR
```

## 🔄 Development vs Production

### Development Setup
```bash
export FLASK_ENV=development
python app.py
```

### Production Deployment
```bash
export FLASK_ENV=production
export SECRET_KEY="your-production-secret"
gunicorn --bind 0.0.0.0:8000 app:app
```

## 📈 Optimization

### Dependencies
- Original: 209 packages
- Optimized: ~10 essential packages
- Reduction: ~95% smaller

### Performance Improvements
- Model loading optimized
- Removed debug visualizations
- Added caching mechanisms
- Error handling & recovery

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/new-feature`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/new-feature`)
5. Create Pull Request

## 📜 License

This project is licensed under the MIT License.

## 📞 Support

For issues and questions:
- Check the troubleshooting section
- Review logs for error details
- Open an issue with system details

## 🔮 Future Enhancements

- [ ] Real-time video processing
- [ ] Multiple country license plate formats
- [ ] API endpoints for integration
- [ ] Database storage
- [ ] Batch processing
- [ ] Docker containerization