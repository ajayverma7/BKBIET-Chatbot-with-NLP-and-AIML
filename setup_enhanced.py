#!/usr/bin/env python
"""
Enhanced BKBIET Chatbot - Setup & Verification Script
Installs dependencies and verifies all pretrained models are working
"""

import sys
import os
import subprocess
from pathlib import Path

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60)

def print_status(status, message):
    """Print status message"""
    icons = {
        'success': '✅',
        'error': '❌',
        'warning': '⚠️',
        'info': 'ℹ️'
    }
    print(f"{icons.get(status, '•')} {message}")

def check_python_version():
    """Verify Python 3.8+"""
    print_header("Python Version Check")
    
    version = sys.version_info
    if version.major >= 3 and version.minor >= 8:
        print_status('success', f"Python {version.major}.{version.minor}.{version.micro} ✓")
        return True
    else:
        print_status('error', f"Python 3.8+ required, found {version.major}.{version.minor}")
        return False

def install_requirements():
    """Install packages from requirements.txt"""
    print_header("Installing Dependencies")
    
    try:
        # Upgrade pip first
        print_status('info', "Upgrading pip...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
        
        # Install requirements
        print_status('info', "Installing packages from requirements.txt...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        
        print_status('success', "All dependencies installed successfully!")
        return True
    except Exception as e:
        print_status('error', f"Failed to install dependencies: {e}")
        return False

def test_imports():
    """Test all critical imports"""
    print_header("Testing Imports")
    
    imports_to_test = [
        ("Flask", "flask"),
        ("TensorFlow", "tensorflow"),
        ("NLTK", "nltk"),
        ("scikit-learn", "sklearn"),
        ("Transformers", "transformers"),
        ("Torch", "torch"),
        ("FuzzyWuzzy", "fuzzywuzzy"),
    ]
    
    all_success = True
    for display_name, module_name in imports_to_test:
        try:
            __import__(module_name)
            print_status('success', f"{display_name} imported successfully")
        except ImportError:
            print_status('error', f"{display_name} import failed - install manually")
            all_success = False
    
    return all_success

def verify_env_file():
    """Check if .env file exists for configuration"""
    print_header("Environment Configuration")
    
    env_path = Path(".env")
    
    if env_path.exists():
        print_status('success', ".env file found")
        return True
    else:
        print_status('warning', ".env file not found")
        print("\n  Creating template .env file...")
        
        env_template = """# BKBIET Chatbot Configuration

# Flask Configuration
FLASK_ENV=development
FLASK_DEBUG=True
SECRET_KEY=dev-secret-key-change-in-prod

# Admin Credentials (change these in production!)
ADMIN_USERNAME=admin
ADMIN_PASSWORD=admin123

# Optional: Model Paths
# MODEL_PATH=./bkbiet_chatbot_model.h5
# INTENTS_PATH=./intents.json
"""
        
        with open(env_path, 'w') as f:
            f.write(env_template)
        
        print_status('success', "Template .env created")
        return True

def test_chatbot_engine():
    """Try importing and instantiating ChatbotEngine"""
    print_header("Testing ChatbotEngine")
    
    try:
        print_status('info', "Importing ChatbotEngine...")
        from chatbot_engine import ChatbotEngine
        
        print_status('info', "Initializing ChatbotEngine (this may take a moment)...")
        engine = ChatbotEngine()
        
        print_status('success', "ChatbotEngine initialized successfully!")
        print_status('info', f"  • Intents: {engine.intents is not None}")
        print_status('info', f"  • Zero-shot classifier: {engine.zero_shot_classifier is not None}")
        print_status('info', f"  • Sentiment analyzer: {engine.sentiment_analyzer is not None}")
        
        return True
    except Exception as e:
        print_status('error', f"ChatbotEngine initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_model_loading():
    """Try loading the trained model"""
    print_header("Testing Model Loading")
    
    try:
        from chatbot_engine import ChatbotEngine
        
        engine = ChatbotEngine()
        
        print_status('info', "Loading intents.json...")
        if engine.load_intents():
            print_status('success', "Intents loaded successfully")
        else:
            print_status('warning', "Could not load intents.json (may not exist yet)")
        
        print_status('info', "Loading trained model...")
        if engine.load_model_data():
            print_status('success', "Model loaded successfully")
        else:
            print_status('warning', "Trained model not found (run train_model.py to create it)")
        
        return True
    except Exception as e:
        print_status('error', f"Model loading test failed: {e}")
        return False


def print_summary(results):
    """Print summary of all tests"""
    print_header("Setup Summary")
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    print(f"\nTests Passed: {passed}/{total}\n")
    
    for test_name, result in results.items():
        status = 'success' if result else 'error'
        print_status(status, test_name)
    
    if passed == total:
        print_status('success', "\n✅ All systems ready! Start the app with: python app.py")
        return True
    else:
        print_status('warning', "\n⚠️ Some tests failed. See above for details.")
        return False

def main():
    """Run all setup checks"""
    print_header("BKBIET Chatbot - Enhanced Setup")
    
    results = {}
    
    # Run checks in order
    results['Python Version'] = check_python_version()
    
    if not results['Python Version']:
        print_status('error', "Setup cannot continue")
        return False
    
    results['Dependencies Installation'] = install_requirements()
    results['Imports'] = test_imports()
    results['Environment Configuration'] = verify_env_file()
    results['ChatbotEngine'] = test_chatbot_engine()
    results['Model Loading'] = test_model_loading()
    
    return print_summary(results)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
