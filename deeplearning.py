"""
Deep Learning module for ANPR (Automatic Number Plate Recognition).
Handles YOLO object detection, OCR processing, and character segmentation.
"""

import numpy as np
import cv2
import pytesseract as pt
import logging
import os
from pathlib import Path
from seg import segment_characters

# Configure logging
logger = logging.getLogger(__name__)

# Default configuration (can be overridden)
DEFAULT_CONFIG = {
    'INPUT_WIDTH': 640,
    'INPUT_HEIGHT': 640,
    'MODEL_PATH': './static/models/best.onnx',
    'CONFIDENCE_THRESHOLD': 0.4,
    'CLASS_SCORE_THRESHOLD': 0.25,
    'NMS_THRESHOLD': 0.45,
    'TESSERACT_CONFIG': '--psm 6'
}

class ANPRModel:
    """ANPR Model class for handling YOLO detection and OCR."""
    
    def __init__(self, config=None):
        """Initialize the ANPR model with configuration."""
        self.config = config or DEFAULT_CONFIG
        self.net = None
        self._load_model()
    
    def _load_model(self):
        """Load the YOLO model."""
        try:
            model_path = self.config.get('MODEL_PATH', DEFAULT_CONFIG['MODEL_PATH'])
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model file not found: {model_path}")
            
            self.net = cv2.dnn.readNetFromONNX(model_path)
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            logger.info(f"Model loaded successfully from {model_path}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

# Global model instance (lazy loading)
_model_instance = None

def get_model():
    """Get or create the global model instance."""
    global _model_instance
    if _model_instance is None:
        _model_instance = ANPRModel()
    return _model_instance



def get_detections(img, net, config=None):
    """
    Get detections from YOLO model.
    
    Args:
        img (numpy.ndarray): Input image
        net: YOLO model network
        config (dict): Configuration parameters
        
    Returns:
        tuple: (processed_image, detections)
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    try:
        image = img.copy()
        row, col, d = image.shape

        max_rc = max(row, col)
        input_image = np.zeros((max_rc, max_rc, 3), dtype=np.uint8)
        input_image[0:row, 0:col] = image

        input_width = config.get('INPUT_WIDTH', DEFAULT_CONFIG['INPUT_WIDTH'])
        input_height = config.get('INPUT_HEIGHT', DEFAULT_CONFIG['INPUT_HEIGHT'])
        
        blob = cv2.dnn.blobFromImage(
            input_image, 1/255, (input_width, input_height), 
            swapRB=True, crop=False
        )
        net.setInput(blob)
        preds = net.forward()
        detections = preds[0]
        
        return input_image, detections
    
    except Exception as e:
        logger.error(f"Error in get_detections: {e}")
        raise

def non_maximum_supression(input_image, detections, config=None):
    """
    Apply Non-Maximum Suppression to filter overlapping detections.
    
    Args:
        input_image (numpy.ndarray): Processed input image
        detections (numpy.ndarray): Raw model detections
        config (dict): Configuration parameters
        
    Returns:
        tuple: (boxes, confidences, indices)
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    try:
        boxes = []
        confidences = []

        image_w, image_h = input_image.shape[:2]
        input_width = config.get('INPUT_WIDTH', DEFAULT_CONFIG['INPUT_WIDTH'])
        input_height = config.get('INPUT_HEIGHT', DEFAULT_CONFIG['INPUT_HEIGHT'])
        
        x_factor = image_w / input_width
        y_factor = image_h / input_height

        confidence_threshold = config.get('CONFIDENCE_THRESHOLD', DEFAULT_CONFIG['CONFIDENCE_THRESHOLD'])
        class_score_threshold = config.get('CLASS_SCORE_THRESHOLD', DEFAULT_CONFIG['CLASS_SCORE_THRESHOLD'])

        for i in range(len(detections)):
            row = detections[i]
            confidence = row[4]  
            if confidence > confidence_threshold:
                class_score = row[5]  
                if class_score > class_score_threshold:
                    cx, cy, w, h = row[0:4]

                    left = int((cx - 0.5*w)*x_factor)
                    top = int((cy - 0.5*h)*y_factor)
                    width = int(w*x_factor)
                    height = int(h*y_factor)
                    box = np.array([left, top, width, height])

                    confidences.append(confidence)
                    boxes.append(box)

        if not boxes:
            logger.warning("No detections found after filtering")
            return [], [], []

        boxes_np = np.array(boxes).tolist()
        confidences_np = np.array(confidences).tolist()
        nms_threshold = config.get('NMS_THRESHOLD', DEFAULT_CONFIG['NMS_THRESHOLD'])
        
        index = cv2.dnn.NMSBoxes(boxes_np, confidences_np, class_score_threshold, nms_threshold)
        if len(index) > 0:
            index = np.array(index).flatten()
        else:
            index = []
        
        return boxes_np, confidences_np, index
    
    except Exception as e:
        logger.error(f"Error in non_maximum_supression: {e}")
        return [], [], []


def extract_text(image, bbox, config=None):
    """
    Extract text from a bounding box region using OCR.
    
    Args:
        image (numpy.ndarray): Input image
        bbox (tuple): Bounding box coordinates (x, y, w, h)
        config (dict): Configuration parameters
        
    Returns:
        str: Extracted text from the region
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    try:
        x, y, w, h = bbox
        roi = image[y:y+h, x:x+w]

        # Check if ROI is valid
        if 0 in roi.shape or roi.size == 0:
            logger.warning(f"Invalid ROI shape: {roi.shape}")
            return ''

        # Apply OCR preprocessing
        try:
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        except cv2.error:
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            
        _, thresh_roi = cv2.threshold(gray_roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        inverted_roi = cv2.bitwise_not(thresh_roi)
        
        # Extract text using Tesseract
        tesseract_config = config.get('TESSERACT_CONFIG', DEFAULT_CONFIG['TESSERACT_CONFIG'])
        text = pt.image_to_string(inverted_roi, lang='eng', config=tesseract_config)
        text = text.strip()

        # Save ROI for debugging/analysis
        roi_filename = f'static/roi/roi_{x}_{y}_{w}_{h}.jpg'
        cv2.imwrite(roi_filename, roi)
        logger.debug(f"ROI saved: {roi_filename}")

        # Character segmentation (optional analysis)
        try:
            char = segment_characters(roi)
            if char is not None and len(char) > 0:
                logger.info(f"Segmented {len(char)} characters from ROI")
        except Exception as e:
            logger.warning(f"Character segmentation failed: {e}")

        return text
    
    except Exception as e:
        logger.error(f"Error in extract_text: {e}")
        return ''



def drawings(image, boxes_np, confidences_np, index, config=None):
    """
    Draw bounding boxes and extract text from detected license plates.
    
    Args:
        image (numpy.ndarray): Input image
        boxes_np (list): List of bounding boxes
        confidences_np (list): List of confidence scores
        index (list): List of valid detection indices
        config (dict): Configuration parameters
        
    Returns:
        tuple: (annotated_image, extracted_texts)
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    try:
        logger.debug(f"Processing {len(index)} detections")
        text_list = []
        
        for ind in index:
            try:
                x, y, w, h = boxes_np[ind]
                bb_conf = confidences_np[ind]
                conf_text = 'plate: {:.0f}%'.format(bb_conf*100)
                
                # Extract text from the detected region
                license_text = extract_text(image, boxes_np[ind], config)
                
                # Draw bounding box and annotations
                cv2.rectangle(image, (x, y), (x+w, y+h), (255, 0, 255), 2)
                cv2.rectangle(image, (x, y-30), (x+w, y), (255, 0, 255), -1)
                cv2.rectangle(image, (x, y+h), (x+w, y+h+30), (0, 0, 0), -1)

                cv2.putText(image, conf_text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
                cv2.putText(image, license_text, (x, y+h+27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)
                
                if license_text.strip():  # Only add non-empty text
                    text_list.append(license_text)
                    logger.info(f"Extracted text: '{license_text}' (confidence: {bb_conf:.2f})")
                
            except Exception as e:
                logger.error(f"Error processing detection {ind}: {e}")
                continue

        return image, text_list
    
    except Exception as e:
        logger.error(f"Error in drawings function: {e}")
        return image, []


def predictions(img, net, config=None):
    """
    Run complete prediction pipeline on an image.
    
    Args:
        img (numpy.ndarray): Input image
        net: YOLO model network
        config (dict): Configuration parameters
        
    Returns:
        tuple: (result_image, extracted_texts)
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    try:
        input_image, detections = get_detections(img, net, config)
        boxes_np, confidences_np, index = non_maximum_supression(input_image, detections, config)
        result_img, text = drawings(img, boxes_np, confidences_np, index, config)
        return result_img, text
    
    except Exception as e:
        logger.error(f"Error in predictions: {e}")
        return img, []


def object_detection(path, filename):
    """
    Main function for license plate detection and text extraction.
    
    Args:
        path (str): Path to input image
        filename (str): Output filename
        
    Returns:
        list: List of extracted license plate texts
    """
    try:
        # Read image
        if not os.path.exists(path):
            logger.error(f"Image file not found: {path}")
            return []
        
        image = cv2.imread(path)
        if image is None:
            logger.error(f"Failed to load image: {path}")
            return []
        
        image = np.array(image, dtype=np.uint8)
        logger.info(f"Processing image: {path} (shape: {image.shape})")
        
        # Get model and run predictions
        model = get_model()
        result_img, text_list = predictions(image, model.net)
        
        # Save result image
        output_path = f'./static/predict/{filename}'
        cv2.imwrite(output_path, result_img)
        logger.info(f"Result saved to: {output_path}")
        
        return text_list
    
    except Exception as e:
        logger.error(f"Error in object_detection: {e}")
        return []

def apply_brightness_contrast(input_img, brightness = 0, contrast = 0):
    
        if brightness != 0:
            if brightness > 0:
                shadow = brightness
                highlight = 255
            else:
                shadow = 0
                highlight = 255 + brightness
            alpha_b = (highlight - shadow)/255
            gamma_b = shadow
            
            buf = cv2.addWeighted(input_img, alpha_b, input_img, 0, gamma_b)
        else:
            buf = input_img.copy()
        
        if contrast != 0:
            f = 131*(contrast + 127)/(127*(131-contrast))
            alpha_c = f
            gamma_c = 127*(1-f)
            
            buf = cv2.addWeighted(buf, alpha_c, buf, 0, gamma_c)

        return buf


# def segment_characters(image_path):
#     img = cv2.imread(image_path)
#     r_img = cv2.resize(img, (400, 100))
#     g_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     r_img = cv2.resize(g_img, (400, 100))
#     b_img = cv2.bilateralFilter(r_img, 9, 70, 70)
#     ce_img = cv2.Canny(b_img, 30, 130)

#     horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 1))
#     remove_horizontal = cv2.morphologyEx(ce_img, cv2.MORPH_OPEN, horizontal_kernel, iterations=8)
#     cnts = cv2.findContours(remove_horizontal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     cnts = cnts[0] if len(cnts) == 2 else cnts[1]

#     for c in cnts:
#         cv2.drawContours(ce_img, [c], -1, (0, 0, 0), 5)

#     vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 20))
#     remove_vertical = cv2.morphologyEx(ce_img, cv2.MORPH_OPEN, vertical_kernel, iterations=8)
#     cnts = cv2.findContours(remove_vertical, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     cnts = cnts[0] if len(cnts) == 2 else cnts[1]

#     for c in cnts:
#         cv2.drawContours(ce_img, [c], -1, (0, 0, 0), 5)

#     # Blob Removal
#     br_img = morphology.remove_small_objects(ce_img.astype(bool), min_size=50, connectivity=3).astype(int)
#     mask_x, mask_y = np.where(br_img == 0)
#     ce_img[mask_x, mask_y] = 0

#     # Contours
#     contours, hierarchy = cv2.findContours(ce_img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     sorted_contours = sorted(contours, key=lambda contour: cv2.boundingRect(contour)[0])

#     bounding_boxes = []

#     for i, ctr in enumerate(sorted_contours):
#         epsilon = 0.02 * cv2.arcLength(ctr, True)
#         approx = cv2.approxPolyDP(ctr, epsilon, True)
#         x, y, w, h = cv2.boundingRect(approx)
#         area = w * h
#         perimeter = cv2.arcLength(approx, True)
#         aspect_ratio = float(w) / h

#         if 350 < area < 2800 and 80 < perimeter < 475 and 0.15 < aspect_ratio < 2.2 and w < 100 and h < 70:
#             bounding_boxes.append((x, y, w, h))

#     for bbox in bounding_boxes:
#         x, y, w, h = bbox
#         cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

#     plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
#     plt.show()

#     return bounding_boxes