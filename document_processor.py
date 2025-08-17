import os
import io
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import cv2
import numpy as np
from typing import List, Dict, Any
import hashlib
import json
from datetime import datetime
import uuid

class EnhancedDocumentProcessor:
    def __init__(self, downloads_dir="./downloads", images_dir="./extracted_images"):
        self.downloads_dir = downloads_dir
        self.images_dir = images_dir
        os.makedirs(images_dir, exist_ok=True)
        
        # Configure pytesseract path if needed (Windows)
        pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    
    def extract_content_from_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Extract text, images, and metadata from PDF"""
        doc = fitz.open(pdf_path)
        
        content = {
            'text_content': [],
            'image_content': [],
            'metadata': {
                'filename': os.path.basename(pdf_path),
                'page_count': len(doc),
                'file_hash': self._get_file_hash(pdf_path),
                'processed_at': datetime.now().isoformat()
            }
        }  # Missing closing bracket was here
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            
            # Extract text
            text = page.get_text()
            if text.strip():
                content['text_content'].append({
                    'page': page_num + 1,
                    'text': text,
                    'chunk_id': str(uuid.uuid4())
                })
            
            # Extract images
            image_list = page.get_images()
            for img_index, img in enumerate(image_list):
                image_content = self._extract_image_content(doc, img, page_num, img_index)
                if image_content:
                    content['image_content'].append(image_content)
        
        doc.close()
        return content

    
    def _extract_image_content(self, doc, img, page_num: int, img_index: int) -> Dict[str, Any]:
        """Extract and OCR process images"""
        try:
            xref = img[0]
            pix = fitz.Pixmap(doc, xref)
            
            if pix.n - pix.alpha < 4:  # Skip if not RGB/RGBA
                # Convert to PIL Image
                img_data = pix.tobytes("ppm")
                pil_image = Image.open(io.BytesIO(img_data))
                
                # Save image
                image_filename = f"page_{page_num+1}_img_{img_index}.png"
                image_path = os.path.join(self.images_dir, image_filename)
                pil_image.save(image_path)
                
                # Enhance image for better OCR
                enhanced_image = self._enhance_image_for_ocr(pil_image)
                
                # Extract text using OCR
                ocr_text = pytesseract.image_to_string(enhanced_image, config='--psm 6')
                
                # Try handwriting recognition with different PSM modes
                handwriting_text = pytesseract.image_to_string(
                    enhanced_image,
                    config='--psm 8 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz '
                )  # Fixed: Added missing closing bracket
                
                pix = None
                
                return {
                    'page': page_num + 1,
                    'image_path': image_path,
                    'ocr_text': ocr_text.strip(),
                    'handwriting_text': handwriting_text.strip(),
                    'chunk_id': str(uuid.uuid4())
                }  # Fixed: Added missing closing bracket
            
            pix = None
            
        except Exception as e:
            print(f"Error processing image on page {page_num}: {e}")
            return None

    
    def _enhance_image_for_ocr(self, pil_image: Image.Image) -> Image.Image:
        """Enhance image quality for better OCR results"""
        # Convert PIL to OpenCV
        opencv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        # Convert to grayscale
        gray = cv2.cvtColor(opencv_image, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Apply threshold to get binary image
        _, threshold = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Apply morphological operations to clean up
        kernel = np.ones((1, 1), np.uint8)
        processed = cv2.morphologyEx(threshold, cv2.MORPH_CLOSE, kernel)
        processed = cv2.morphologyEx(processed, cv2.MORPH_OPEN, kernel)
        
        # Convert back to PIL
        return Image.fromarray(processed)
    
    def _get_file_hash(self, filepath: str) -> str:
        """Generate MD5 hash of file for duplicate detection"""
        hash_md5 = hashlib.md5()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
