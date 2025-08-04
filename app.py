from flask import Flask, render_template, request, flash, redirect, url_for
import os 
import secrets
import logging
from werkzeug.utils import secure_filename
from config import config
from deeplearning import object_detection

def create_app(config_name='default'):
    """Application factory function."""
    app = Flask(__name__)
    
    # Load configuration
    app.config.from_object(config[config_name])
    
    # Ensure directories exist
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['PREDICT_FOLDER'], exist_ok=True)
    os.makedirs(app.config['ROI_FOLDER'], exist_ok=True)
    os.makedirs(app.config['LOG_FILE'].parent, exist_ok=True)
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, app.config['LOG_LEVEL']),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(app.config['LOG_FILE']),
            logging.StreamHandler()
        ]
    )
    
    return app

# Create app instance
app = create_app(os.environ.get('FLASK_ENV', 'default'))
logger = logging.getLogger(__name__)

def allowed_file(filename):
    """Check if the uploaded file has an allowed extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def get_secure_filename(filename):
    """Generate a secure filename with timestamp."""
    if filename:
        # Get file extension
        ext = filename.rsplit('.', 1)[1].lower() if '.' in filename else ''
        # Generate secure filename with random prefix
        secure_name = secure_filename(filename)
        unique_filename = f"{secrets.token_hex(8)}_{secure_name}"
        return unique_filename
    return None



@app.route('/', methods=['POST', 'GET'])
def index():
    if request.method == 'POST':
        try:
            # Check if file was uploaded
            if 'image_name' not in request.files:
                flash('No file selected', 'error')
                return redirect(request.url)
            
            upload_file = request.files['image_name']
            
            # Check if file is empty
            if upload_file.filename == '':
                flash('No file selected', 'error')
                return redirect(request.url)
            
            # Validate file type
            if not allowed_file(upload_file.filename):
                flash(f'Invalid file type. Allowed types: {", ".join(app.config["ALLOWED_EXTENSIONS"])}', 'error')
                return redirect(request.url)
            
            # Generate secure filename
            secure_filename_result = get_secure_filename(upload_file.filename)
            if not secure_filename_result:
                flash('Invalid filename', 'error')
                return redirect(request.url)
            
            # Save file securely
            path_save = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename_result)
            upload_file.save(path_save)
            
            logger.info(f"File uploaded: {secure_filename_result}")
            
            # Process image for license plate detection
            text_list = object_detection(path_save, secure_filename_result)
            
            if not text_list:
                flash('No license plates detected in the image', 'warning')
                text_list = []
            
            logger.info(f"Detected text: {text_list}")
            
            # Clean text (remove non-alphanumeric characters)
            def remove_non_alphanumeric(text):
                import re
                return re.sub(r'[^a-zA-Z0-9]', '', str(text))
            
            cleaned_text = [remove_non_alphanumeric(text) for text in text_list if text]
            combined_text = ''.join(cleaned_text)
            
            return render_template(
                'index.html',
                upload=True,
                upload_image=secure_filename_result,
                text=text_list,
                no=len(text_list),
                rol=combined_text
            )
            
        except Exception as e:
            logger.error(f"Error processing upload: {str(e)}")
            flash('Error processing image. Please try again.', 'error')
            return redirect(request.url)
    
    return render_template('index.html', upload=False)


if __name__ =="__main__":
    app.run(debug=True)







