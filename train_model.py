"""
BKBIET Chatbot Training Script
==============================

This script trains a comprehensive NLP model that combines:
1. BKBIET-specific intents from intents.json
2. General conversation data from daily_dialog dataset
3. Advanced neural network architecture for better accuracy

Created by: Ajay Verma, Ajay Kumavat, Aman Choudhary, Shubham
"""

import json
import pickle
import numpy as np
import pandas as pd
import nltk
import re
import random
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout, LSTM, Embedding, GlobalMaxPooling1D
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    print(f"TensorFlow {tf.__version__} loaded successfully")
except ImportError as e:
    print(f"❌ TensorFlow import error: {e}")
    print("Please install TensorFlow: pip install tensorflow")
    exit(1)
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from datasets import load_dataset
import matplotlib.pyplot as plt
import seaborn as sns
try:
    from fuzzywuzzy import fuzz, process
    from sklearn.feature_extraction.text import TfidfVectorizer
except ImportError:
    print("⚠️ FuzzyWuzzy not installed. Spell correction will be disabled.")
    fuzz = None
    process = None
from nltk.stem import WordNetLemmatizer
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Reproducibility
np.random.seed(42)
random.seed(42)
try:
    tf.random.set_seed(42)
except Exception:
    pass

class BKBIETChatbotTrainer:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.intents = None
        self.words = []
        self.classes = []
        self.documents = []
        self.ignore_letters = ['?', '.', ',', '!', ';', ':']
        self.model = None
        self.label_encoder = LabelEncoder()
        self.vectorizer = None
        self.max_len = 20
        self.vocab_size = 10000
        
        # Download required NLTK data
        self._download_nltk_data()
        
    def _download_nltk_data(self):
        """Download required NLTK datasets"""
        nltk_downloads = ['punkt', 'wordnet', 'stopwords', 'omw-1.4']
        for item in nltk_downloads:
            try:
                nltk.data.find(f'tokenizers/{item}')
            except LookupError:
                try:
                    nltk.download(item, quiet=True)
                except:
                    pass
    
    def load_bkbiet_intents(self):
        """Load BKBIET-specific intents from JSON file"""
        print("📚 Loading BKBIET intents...")
        try:
            with open('intents.json', 'r', encoding='utf-8') as file:
                self.intents = json.load(file)
            
            # Validate JSON structure
            if 'intents' not in self.intents:
                print("❌ Invalid JSON structure: missing 'intents' key")
                return False
            
            if not isinstance(self.intents['intents'], list):
                print("❌ Invalid JSON structure: 'intents' should be a list")
                return False
            
            print(f"✅ Loaded {len(self.intents['intents'])} BKBIET intent categories")
            
            # Validate each intent
            valid_intents = 0
            for i, intent in enumerate(self.intents['intents']):
                if isinstance(intent, dict) and 'patterns' in intent and 'tag' in intent:
                    valid_intents += 1
                else:
                    print(f"⚠️ Intent {i} is missing required fields (patterns/tag)")
            
            print(f"✅ Found {valid_intents} valid intents")
            return True
            
        except FileNotFoundError:
            print("❌ intents.json file not found!")
            return False
        except json.JSONDecodeError as e:
            print(f"❌ Invalid JSON format: {e}")
            return False
        except Exception as e:
            print(f"❌ Error loading intents: {e}")
            return False
    
    def load_daily_dialog_dataset(self):
        """Load and process daily_dialog dataset for general conversations"""
        print("🌐 Loading daily_dialog dataset for general conversations...")
        try:
            # Load the dataset
            dataset = load_dataset("daily_dialog")
            train_data = dataset['train']
            
            # Process conversations
            general_intents = []
            
            # Common conversation categories
            conversation_categories = {
                'greeting': ['hello', 'hi', 'hey', 'good morning', 'good afternoon', 'good evening'],
                'goodbye': ['bye', 'goodbye', 'see you', 'take care', 'farewell'],
                'thanks': ['thank you', 'thanks', 'appreciate', 'grateful'],
                'how_are_you': ['how are you', 'how do you do', 'how are things'],
                'weather': ['weather', 'sunny', 'rainy', 'cloudy', 'temperature'],
                'time': ['time', 'date', 'today', 'tomorrow', 'yesterday'],
                'compliment': ['good job', 'well done', 'excellent', 'amazing', 'great'],
                'help': ['help me', 'can you help', 'need assistance', 'support'],
                'general_question': ['what', 'how', 'why', 'when', 'where', 'who']
            }
            
            # Sample conversations from daily_dialog
            sample_size = min(1000, len(train_data))  # Limit to 1000 conversations
            
            for i in range(sample_size):
                dialog = train_data[i]['dialog']
                
                for j in range(0, len(dialog)-1, 2):  # Take pairs of user-bot exchanges
                    if j+1 < len(dialog):
                        user_msg = dialog[j].lower().strip()
                        bot_response = dialog[j+1].lower().strip()
                        
                        # Categorize based on keywords
                        category = 'general_conversation'
                        for cat, keywords in conversation_categories.items():
                            if any(keyword in user_msg for keyword in keywords):
                                category = cat
                                break
                        
                        # Add to general intents
                        general_intents.append({
                            'tag': category,
                            'patterns': [user_msg],
                            'responses': [bot_response]
                        })
            
            print(f"✅ Processed {len(general_intents)} general conversation samples")
            return general_intents
            
        except Exception as e:
            print(f"⚠️ Could not load daily_dialog dataset: {e}")
            print("📝 Using fallback general conversation data...")
            
            # Fallback general conversation data
            return [
                {
                    'tag': 'general_greeting',
                    'patterns': ['how are you doing', 'how are things', 'whats up', 'how is it going'],
                    'responses': ['I am doing well, thank you! How can I help you with BKBIET information?', 'Great! What would you like to know about our college?']
                },
                {
                    'tag': 'general_compliment',
                    'patterns': ['you are smart', 'good bot', 'nice work', 'well done', 'impressive'],
                    'responses': ['Thank you! I try my best to help with BKBIET queries.', 'I appreciate that! What else can I help you with?']
                },
                {
                    'tag': 'general_help',
                    'patterns': ['can you help me', 'i need help', 'help me please', 'assist me'],
                    'responses': ['Of course! I can help you with BKBIET information. What would you like to know?', 'I am here to help! Ask me about admissions, courses, fees, or facilities.']
                }
            ]
    
    def enhanced_preprocessing(self):
        """Enhanced preprocessing for better word recognition"""
        # Extract ALL words from patterns and responses
        all_words = []
        
        for intent in self.intents['intents']:
            # Process patterns (with safety check)
            if 'patterns' in intent:
                for pattern in intent['patterns']:
                    if isinstance(pattern, str) and pattern.strip():
                        words = nltk.word_tokenize(pattern.lower())
                        all_words.extend(words)
            
            # Process responses too (important!)
            if 'responses' in intent:
                for response in intent['responses']:
                    if isinstance(response, str) and response.strip():
                        words = nltk.word_tokenize(response.lower())
                        all_words.extend(words)
        
        # Create comprehensive vocabulary
        self.vocabulary = sorted(list(set(all_words)))
        print(f"Total vocabulary: {len(self.vocabulary)} unique words")
        
        return self.vocabulary

    def create_ngram_features(self, text, n=3):
        """Create character n-grams for better pattern matching"""
        # Character n-grams
        char_ngrams = [text[i:i+n] for i in range(len(text)-n+1)]
        
        # Word n-grams
        words = text.split()
        word_ngrams = [' '.join(words[i:i+n]) for i in range(len(words)-n+1)]
        
        return char_ngrams + word_ngrams

    def augment_training_data(self):
        """Create variations of existing patterns"""
        augmented_patterns = []
        
        for intent in self.intents['intents']:
            if 'patterns' not in intent or 'tag' not in intent:
                continue
                
            for pattern in intent['patterns']:
                if isinstance(pattern, str) and pattern.strip():
                    # Original pattern
                    augmented_patterns.append((pattern, intent['tag']))
                    
                    # Add variations
                    # Remove punctuation
                    clean_pattern = re.sub(r'[^\w\s]', '', pattern)
                    if clean_pattern.strip():
                        augmented_patterns.append((clean_pattern, intent['tag']))
                    
                    # Add with different cases
                    augmented_patterns.append((pattern.upper(), intent['tag']))
                    augmented_patterns.append((pattern.title(), intent['tag']))
        
        # Inject additional synonyms/phrases for problematic intents
        synonyms_map = {
            'campus_blocks': [
                'blocks in bkbiet', 'campus blocks', 'building blocks', 'buildings in campus',
                'a block', 'b block', 'c block', 'd block', 'e block'
            ],
            'weekend_life': [
                'weekend life', 'sunday life', 'weekend activities'
            ],
            'day_in_life': [
                'weekday life', 'weekdays life', 'daily routine', 'normal day'
            ],
            'sports_extracurricular': [
                'sports complex', 'sports facilities', 'indoor games', 'playground', 'gym'
            ],
            'specific_location_university': [
                'where is university cell', 'university cell location'
            ],
            'specific_location_canteen': [
                'where is canteen', 'canteen location'
            ],
            'specific_location_library': [
                'where is library', 'library location'
            ],
        }
        existing_tags = {i.get('tag') for i in self.intents['intents'] if isinstance(i, dict)}
        for tag, extra_patterns in synonyms_map.items():
            if tag in existing_tags:
                for p in extra_patterns:
                    augmented_patterns.append((p, tag))
        
        print(f"Generated {len(augmented_patterns)} augmented patterns")
        return augmented_patterns

    def train_spell_corrector(self):
        """Train spell corrector on your specific vocabulary"""
        # Extract all words from intents
        college_vocabulary = set()
        
        for intent in self.intents['intents']:
            if 'patterns' in intent:
                for pattern in intent['patterns']:
                    if isinstance(pattern, str):
                        words = pattern.lower().split()
                        college_vocabulary.update(words)
            if 'responses' in intent:
                for response in intent['responses']:
                    if isinstance(response, str):
                        words = response.lower().split()
                        college_vocabulary.update(words)
        
        # Add BKBIET specific terms
        bkbiet_terms = [
            'bkbiet', 'pilani', 'rajasthan', 'naac', 'aicte', 'btu', 'nba',
            'cse', 'ece', 'eee', 'vlsi', 'ai', 'ds', 'it', 'reap', 'jee',
            'gate', 'hostel', 'canteen', 'library', 'placement', 'admission',
            'birla', 'engineering', 'technology', 'college', 'university'
        ]
        
        college_vocabulary.update(bkbiet_terms)
        self.spell_vocabulary = list(college_vocabulary)
        print(f"Spell correction vocabulary: {len(self.spell_vocabulary)} words")

    def preprocess_data(self):
        """Enhanced preprocessing with augmentation and advanced features"""
        print("Preprocessing training data with enhancements...")
        
        # Run enhanced preprocessing
        self.enhanced_preprocessing()
        self.train_spell_corrector()
        
        # Get augmented training data
        augmented_data = self.augment_training_data()
        
        # Process augmented BKBIET intents
        bkbiet_patterns = 0
        for pattern, tag in augmented_data:
            if isinstance(pattern, str) and pattern.strip():
                word_list = nltk.word_tokenize(pattern.lower())
                self.words.extend(word_list)
                self.documents.append((word_list, tag))
                if tag not in self.classes:
                    self.classes.append(tag)
                bkbiet_patterns += 1
        
        # Process general conversation data
        general_intents = self.load_daily_dialog_dataset()
        general_patterns = 0
        
        for intent in general_intents:
            # Check if intent has required fields
            if 'patterns' not in intent or 'tag' not in intent:
                continue
                
            for pattern in intent['patterns']:
                if isinstance(pattern, str) and pattern.strip():  # Ensure pattern is a non-empty string
                    word_list = nltk.word_tokenize(pattern.lower())
                    self.words.extend(word_list)
                    self.documents.append((word_list, intent['tag']))
                    if intent['tag'] not in self.classes:
                        self.classes.append(intent['tag'])
                    general_patterns += 1
        
        # Clean and lemmatize words
        self.words = [self.lemmatizer.lemmatize(w.lower()) for w in self.words if w not in self.ignore_letters]
        self.words = sorted(list(set(self.words)))
        self.classes = sorted(list(set(self.classes)))
        
        print(f"📊 Training Data Summary:")
        print(f"   • BKBIET Patterns: {bkbiet_patterns}")
        print(f"   • General Patterns: {general_patterns}")
        print(f"   • Total Documents: {len(self.documents)}")
        print(f"   • Intent Classes: {len(self.classes)}")
        print(f"   • Unique Words: {len(self.words)}")
        
        # Check class distribution
        class_counts = {}
        for _, intent_class in self.documents:
            class_counts[intent_class] = class_counts.get(intent_class, 0) + 1
        
        single_sample_classes = [cls for cls, count in class_counts.items() if count == 1]
        if single_sample_classes:
            print(f"⚠️ Classes with only 1 sample: {len(single_sample_classes)}")
            print(f"   Examples: {single_sample_classes[:5]}...")
        
        # Build common words dictionary for spell correction
        self.build_common_words_dictionary()
        
        return True
    
    def build_common_words_dictionary(self):
        """Build a dictionary of common words for spell correction"""
        # College-specific terms
        college_terms = [
            'admission', 'admissions', 'course', 'courses', 'fee', 'fees', 'tuition', 'hostel',
            'placement', 'placements', 'faculty', 'library', 'facilities', 'campus', 'college',
            'engineering', 'technology', 'computer', 'science', 'information', 'electronics',
            'electrical', 'artificial', 'intelligence', 'data', 'bkbiet', 'pilani', 'rajasthan',
            'birla', 'institute', 'university', 'degree', 'bachelor', 'btech', 'semester',
            'examination', 'result', 'scholarship', 'eligibility', 'application', 'contact',
            'address', 'phone', 'email', 'website', 'principal', 'department', 'laboratory',
            'workshop', 'sports', 'cultural', 'technical', 'festival', 'event', 'club',
            'society', 'student', 'students', 'academic', 'curriculum', 'syllabus'
        ]
        
        # Common conversation words
        common_words = [
            'hello', 'hi', 'hey', 'goodbye', 'bye', 'thanks', 'thank', 'you', 'please',
            'help', 'what', 'where', 'when', 'how', 'why', 'who', 'which', 'can', 'could',
            'would', 'should', 'will', 'about', 'tell', 'me', 'information', 'details',
            'know', 'want', 'need', 'like', 'good', 'bad', 'best', 'better', 'great',
            'excellent', 'amazing', 'wonderful', 'nice', 'fine', 'okay', 'yes', 'no'
        ]
        
        # Combine all words
        common_words_dict = list(set(college_terms + common_words + self.words))
        print(f"📝 Built spell correction dictionary with {len(common_words_dict)} words")
        
        # Store for later use (optional)
        self.common_words_dict = common_words_dict
    
    def create_training_data(self):
        """Create training data with improved encoding"""
        print("🏗️ Creating training data...")
        
        # Prepare data for TF-IDF
        corpus = [' '.join([self.lemmatizer.lemmatize(w.lower()) for w in doc[0]]) for doc in self.documents]
        tags = [doc[1] for doc in self.documents]

        # Create and fit the TF-IDF Vectorizer
        self.vectorizer = TfidfVectorizer(max_features=self.vocab_size, ngram_range=(1, 2))
        train_x = self.vectorizer.fit_transform(corpus).toarray()

        # Encode the labels
        self.label_encoder.fit(self.classes)
        encoded_tags = self.label_encoder.transform(tags)
        train_y = tf.keras.utils.to_categorical(encoded_tags, num_classes=len(self.classes))
        
        print(f"✅ Training data shape: X={train_x.shape}, Y={train_y.shape}")
        return train_x, train_y
    
    def build_advanced_model(self, input_shape, output_shape):
        """Build an advanced neural network model"""
        print("🧠 Building advanced neural network...")
        
        model = Sequential([
            # Enhanced input layer for better word understanding
            Dense(512, input_shape=(input_shape,), activation='relu'),
            Dropout(0.3),
            
            # Hidden layers with better capacity
            Dense(256, activation='relu'),
            Dropout(0.3),
            
            Dense(128, activation='relu'),
            Dropout(0.2),
            
            Dense(64, activation='relu'),
            Dropout(0.2),
            
            # Output layer
            Dense(output_shape, activation='softmax')
        ])
        
        # Compile with advanced optimizer
        optimizer = Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999)
        model.compile(
            loss='categorical_crossentropy',
            optimizer=optimizer,
            metrics=[
                'accuracy',
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall')
            ]
        )
        
        print("✅ Model architecture created")
        model.summary()
        return model
    
    def train_model(self, train_x, train_y):
        """Train the model with advanced techniques"""
        print("🚀 Starting model training...")
        
        # Split data for validation
        # Check if we can use stratified split
        y_labels = train_y.argmax(axis=1)
        unique_labels, counts = np.unique(y_labels, return_counts=True)
        min_samples = np.min(counts)
        
        if min_samples >= 2:
            # Use stratified split if all classes have at least 2 samples
            X_train, X_val, y_train, y_val = train_test_split(
                train_x, train_y, test_size=0.2, random_state=42, stratify=y_labels
            )
            print(f"✅ Using stratified split (min samples per class: {min_samples})")
        else:
            # Use regular split if some classes have only 1 sample
            X_train, X_val, y_train, y_val = train_test_split(
                train_x, train_y, test_size=0.2, random_state=42
            )
            print(f"⚠️ Using regular split (some classes have only {min_samples} sample)")
            print(f"   Classes with 1 sample: {len(counts[counts == 1])}")
        
        # Build model
        self.model = self.build_advanced_model(train_x.shape[1], train_y.shape[1])
        
        # Callbacks for better training
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=30, min_delta=1e-3, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=8, min_lr=1e-5)
        ]
        
        # Class weights to handle imbalance
        class_weights_arr = compute_class_weight(class_weight='balanced', classes=np.arange(len(self.classes)), y=y_labels)
        class_weight_dict = {i: w for i, w in enumerate(class_weights_arr)}

        # Train the model
        history = self.model.fit(
            X_train, y_train,
            epochs=300,
            batch_size=8,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            class_weight=class_weight_dict,
            verbose=1
        )
        
        # Evaluate model
        print("\n📊 Model Evaluation:")
        train_loss, train_acc, train_prec, train_rec = self.model.evaluate(X_train, y_train, verbose=0)
        val_loss, val_acc, val_prec, val_rec = self.model.evaluate(X_val, y_val, verbose=0)
        
        print(f"Training   - Loss: {train_loss:.4f}, Accuracy: {train_acc:.4f}")
        print(f"Validation - Loss: {val_loss:.4f}, Accuracy: {val_acc:.4f}")
        print(f"Validation - Precision: {val_prec:.4f}, Recall: {val_rec:.4f}")

        # Classification report & confusion matrix (Validation)
        y_val_true = np.argmax(y_val, axis=1)
        y_val_pred = np.argmax(self.model.predict(X_val, verbose=0), axis=1)
        report = classification_report(y_val_true, y_val_pred, target_names=self.classes, zero_division=0)
        print("\n📄 Classification Report (Validation):\n" + report)
        with open('classification_report.txt', 'w', encoding='utf-8') as f:
            f.write(report)

        cm = confusion_matrix(y_val_true, y_val_pred, labels=list(range(len(self.classes))))
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=False, cmap='Blues')
        plt.title('Confusion Matrix (Validation)')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300)
        plt.close()
        
        # Plot training history
        self.plot_training_history(history)
        
        return history
    
    def plot_training_history(self, history):
        """Plot training metrics"""
        print("📈 Generating training plots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(history.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        
        # Loss
        axes[0, 1].plot(history.history['loss'], label='Training Loss')
        axes[0, 1].plot(history.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        
        # Precision
        axes[1, 0].plot(history.history['precision'], label='Training Precision')
        axes[1, 0].plot(history.history['val_precision'], label='Validation Precision')
        axes[1, 0].set_title('Model Precision')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        
        # Recall
        axes[1, 1].plot(history.history['recall'], label='Training Recall')
        axes[1, 1].plot(history.history['val_recall'], label='Validation Recall')
        axes[1, 1].set_title('Model Recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        print("✅ Training plots saved as 'training_history.png'")
    
    def save_model_and_data(self):
        """Save the trained model and preprocessing data"""
        print("💾 Saving model and data...")
        
        # Save model
        self.model.save('bkbiet_chatbot_model.h5')
        
        # Save preprocessing data
        with open('chatbot_words.pkl', 'wb') as f:
            pickle.dump(self.words, f)
        
        with open('chatbot_classes.pkl', 'wb') as f:
            pickle.dump(self.classes, f)
        
        with open('tfidf_vectorizer.pkl', 'wb') as f:
            pickle.dump(self.vectorizer, f)
            
        # Save training metadata
        metadata = {
            'vocab_size': len(self.words),
            'num_classes': len(self.classes),
            'classes': self.classes,
            'model_version': '2.0',
            'training_date': pd.Timestamp.now().isoformat()
        }
        
        with open('model_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print("✅ Model saved successfully!")
        print(f"   • Model: bkbiet_chatbot_model.h5")
        print(f"   • Words: chatbot_words.pkl")
        print(f"   • Classes: chatbot_classes.pkl")
        print(f"   • Vectorizer: tfidf_vectorizer.pkl")
        print(f"   • Metadata: model_metadata.json")
    
    def test_model(self):
        """Test the model with sample inputs"""
        print("\n🧪 Testing model with sample queries...")
        
        test_queries = [
            "What courses are offered?",
            "Tell me about fees",
            "How are you?",
            "What is the admission process?",
            "Thank you for your help",
            "Where is the college located?",
            "Good morning",
            "Tell me about placements"
        ]
        
        for query in test_queries:
            # Use the TF-IDF vectorizer to transform the query
            # This ensures the input shape matches the model's expectation
            query_vector = self.vectorizer.transform([query]).toarray()
            
            # Predict
            prediction = self.model.predict(query_vector, verbose=0)[0]
            predicted_class = self.classes[np.argmax(prediction)]
            confidence = np.max(prediction)
            
            print(f"Query: '{query}' → Intent: {predicted_class} (Confidence: {confidence:.3f})")
    
    def run_full_training(self):
        """Run the complete training pipeline"""
        print("🎯 BKBIET Chatbot Training Pipeline")
        print("=" * 50)
        
        # Load data
        if not self.load_bkbiet_intents():
            return False
        
        # Preprocess
        self.preprocess_data()
        
        # Create training data
        train_x, train_y = self.create_training_data()
        
        # Train model
        history = self.train_model(train_x, train_y)
        
        # Save everything
        self.save_model_and_data()
        
        # Test model
        self.test_model()
        
        print("\n🎉 Training completed successfully!")
        print("🚀 Your BKBIET chatbot is ready to use!")
        
        return True

def main():
    """Main training function"""
    print("🤖 BKBIET Smart Chatbot - Training Script")
    print("Created by: Ajay Verma, Ajay Kumavat, Aman Choudhary, Shubham")
    print("=" * 60)
    
    # Initialize trainer
    trainer = BKBIETChatbotTrainer()
    
    # Run training
    success = trainer.run_full_training()
    
    if success:
        print("\n✅ Training completed! You can now run the chatbot with:")
        print("   python app.py")
    else:
        print("\n❌ Training failed. Please check the error messages above.")

if __name__ == "__main__":
    main()
