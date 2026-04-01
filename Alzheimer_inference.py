"""
Alzheimer's Disease Detection - Model Inference Engine
Includes model loading, prediction, and Grad-CAM visualization
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import cv2
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class AlzheimerDetectionModel:
    """
    Production-ready Alzheimer's detection model wrapper
    Handles inference, confidence scoring, and explainability
    """
    
    def __init__(self, model_path: str):
        """
        Initialize model and metadata
        
        Args:
            model_path: Path to the trained model (.h5 file)
        """
        self.model_path = model_path
        self.model = None
        self.class_names = ['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']
        self.img_size = (224, 224)
        
        # Load model
        self._load_model()
    
    def _load_model(self):
        """Load the trained Keras model"""
        try:
            self.model = load_model(self.model_path)
            print(f"✅ Model loaded successfully from {self.model_path}")
        except Exception as e:
            print(f"❌ Error loading model: {str(e)}")
            raise
    
    def preprocess_image(self, image_path: str) -> np.ndarray:
        """
        Preprocess image for model inference
        
        Args:
            image_path: Path to image file
            
        Returns:
            Preprocessed image array ready for model
        """
        # Load image
        img = image.load_img(image_path, target_size=self.img_size)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        
        # Normalize (same as training)
        img_array = img_array / 255.0
        
        return img_array
    
    def predict(self, image_path: str) -> dict:
        """
        Make prediction on image
        
        Args:
            image_path: Path to MRI image
            
        Returns:
            Dictionary with predictions and confidence
        """
        # Preprocess
        img_array = self.preprocess_image(image_path)
        
        # Predict
        predictions = self.model.predict(img_array, verbose=0)
        confidence_scores = predictions[0]
        
        # Get top prediction
        predicted_class_idx = np.argmax(confidence_scores)
        predicted_class = self.class_names[predicted_class_idx]
        confidence = float(confidence_scores[predicted_class_idx]) * 100
        
        # Get all predictions with confidence
        all_predictions = {
            self.class_names[i]: float(score) * 100 
            for i, score in enumerate(confidence_scores)
        }
        
        return {
            'predicted_class': predicted_class,
            'confidence': round(confidence, 2),
            'all_predictions': {k: round(v, 2) for k, v in all_predictions.items()},
            'risk_level': self._calculate_risk_level(predicted_class),
            'class_index': int(predicted_class_idx)
        }
    
    def _calculate_risk_level(self, predicted_class: str) -> str:
        """
        Calculate risk level based on prediction
        
        Args:
            predicted_class: The predicted class name
            
        Returns:
            Risk level (Low, Moderate, High, Critical)
        """
        risk_mapping = {
            'NonDemented': 'Low Risk',
            'VeryMildDemented': 'Moderate Risk',
            'MildDemented': 'High Risk',
            'ModerateDemented': 'Critical Risk'
        }
        return risk_mapping.get(predicted_class, 'Unknown')
    
    def generate_gradcam(self, image_path: str, layer_name: str = None) -> np.ndarray:
        """
        Generate Grad-CAM heatmap for model explainability
        Shows which regions of brain the model focused on
        
        Args:
            image_path: Path to MRI image
            layer_name: Name of layer to visualize (default: last conv layer)
            
        Returns:
            Heatmap array (same size as original image)
        """
        # Load and preprocess image
        img = image.load_img(image_path, target_size=self.img_size)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0
        
        # Get the last convolutional layer if not specified
        if layer_name is None:
            # Find last conv layer
            for layer in reversed(self.model.layers):
                if 'conv' in layer.name.lower():
                    layer_name = layer.name
                    break
        
        # Create model for grad computation
        grad_model = tf.keras.models.Model(
            [self.model.inputs],
            [self.model.get_layer(layer_name).output, self.model.output]
        )
        
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            predicted_class = tf.argmax(predictions[0])
            class_channel = predictions[:, predicted_class]
        
        # Compute gradients
        grads = tape.gradient(class_channel, conv_outputs)
        
        # Global average pooling of gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Compute CAM
        conv_outputs = conv_outputs[0]
        cam = conv_outputs @ pooled_grads[..., tf.newaxis]
        cam = tf.squeeze(cam)
        
        # Normalize to 0-255
        cam = tf.maximum(cam, 0) / tf.reduce_max(cam)
        cam = tf.image.resize(tf.expand_dims(cam, axis=-1), self.img_size)
        cam = (cam.numpy()[:, :, 0] * 255).astype(np.uint8)
        
        return cam
    
    def create_visualization(self, image_path: str, heatmap: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        """
        Overlay heatmap on original image
        
        Args:
            image_path: Path to original image
            heatmap: Grad-CAM heatmap
            alpha: Transparency of overlay
            
        Returns:
            Visualization image
        """
        # Load original image
        img = cv2.imread(image_path)
        if img is None:
            # Try PIL if cv2 fails
            from PIL import Image as PILImage
            pil_img = PILImage.open(image_path)
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        
        img = cv2.resize(img, self.img_size)
        
        # Apply colormap to heatmap
        heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        # Overlay
        visualization = cv2.addWeighted(img, 1 - alpha, heatmap_color, alpha, 0)
        
        return visualization


def demo_inference(model_path: str, image_path: str):
    """
    Demo function to test inference
    """
    print("\n" + "="*60)
    print("🧠 ALZHEIMER'S DETECTION SYSTEM - DEMO")
    print("="*60)
    
    # Initialize model
    detector = AlzheimerDetectionModel(model_path)
    
    # Make prediction
    print(f"\n📸 Analyzing image: {image_path}")
    result = detector.predict(image_path)
    
    print(f"\n🎯 PREDICTION RESULTS:")
    print(f"   Predicted Class: {result['predicted_class']}")
    print(f"   Confidence: {result['confidence']}%")
    print(f"   Risk Level: {result['risk_level']}")
    
    print(f"\n📊 ALL PREDICTIONS:")
    for class_name, confidence in result['all_predictions'].items():
        bar = "█" * int(confidence / 5) + "░" * (20 - int(confidence / 5))
        print(f"   {class_name:20} | {bar} | {confidence:.2f}%")
    
    # Generate Grad-CAM
    print(f"\n🔍 Generating Grad-CAM heatmap...")
    heatmap = detector.generate_gradcam(image_path)
    
    print(f"✅ Ready for web deployment!")
    
    return detector, result, heatmap


if __name__ == "__main__":
    # Example usage
    model_path = "models/alzheimers_model_finetuned.h5"
    image_path = "data/test/sample_mri.jpg"
    
    if Path(model_path).exists() and Path(image_path).exists():
        detector, result, heatmap = demo_inference(model_path, image_path)
    else:
        print("⚠️  Model or image not found. Please provide valid paths.")