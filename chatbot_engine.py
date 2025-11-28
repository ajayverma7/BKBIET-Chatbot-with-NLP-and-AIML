import json
import pickle
import numpy as np
import nltk
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import SGD
from sklearn.preprocessing import LabelEncoder
from fuzzywuzzy import fuzz, process
import random
import requests
import os
import re
import time
from datetime import datetime, timedelta
from dotenv import load_dotenv

# Pretrained models from Hugging Face
try:
    from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
    print("✅ Transformers library loaded successfully")
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    print("⚠️ Transformers not installed. Install with: pip install transformers")
    TRANSFORMERS_AVAILABLE = False

class ChatbotEngine:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.intents = None
        self.words = []
        self.classes = []
        self.documents = []
        self.ignore_letters = ['?', '.', ',', '!']
        self.model = None
        self.label_encoder = LabelEncoder()
        self.vectorizer = None
        
        # ===== NEW: Pretrained Models =====
        self.transformer_model = None
        self.tokenizer = None
        self.zero_shot_classifier = None
        self.sentiment_analyzer = None
        
        # Load environment variables for API keys
        load_dotenv()
        
        # ===== Initialize Pretrained Models =====
        self._initialize_pretrained_models()
        
        # FuzzyWuzzy text correction
        self.common_words = []
        self.correction_threshold = 80  # Minimum similarity score for corrections
        
        # Download required NLTK data (with error handling)
        try:
            print("Checking NLTK data...")
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                print("Downloading punkt...")
                nltk.download('punkt', quiet=True)
            
            try:
                nltk.data.find('corpora/wordnet')
            except LookupError:
                print("Downloading wordnet...")
                nltk.download('wordnet', quiet=True)
                
            print("✅ NLTK data ready!")
        except Exception as e:
            print(f"⚠️ Warning: Could not download NLTK data: {e}")
            print("Continuing without NLTK downloads...")
    
    def _initialize_pretrained_models(self):
        """Initialize Hugging Face pretrained models for enhanced NLP"""
        if not TRANSFORMERS_AVAILABLE:
            print("⚠️ Transformers not available. Using fallback models only.")
            return
        
        try:
            print("🚀 Initializing pretrained models...")
            
            # 1. Zero-shot classification (for intent detection without training)
            try:
                print("   • Loading Zero-shot classifier...")
                self.zero_shot_classifier = pipeline(
                    "zero-shot-classification",
                    model="facebook/bart-large-mnli"
                )
                print("   ✅ Zero-shot classifier loaded")
            except Exception as e:
                print(f"   ⚠️ Could not load zero-shot classifier: {e}")
            
            # 2. Sentiment Analysis
            try:
                print("   • Loading Sentiment analyzer...")
                self.sentiment_analyzer = pipeline(
                    "sentiment-analysis",
                    model="distilbert-base-uncased-finetuned-sst-2-english"
                )
                print("   ✅ Sentiment analyzer loaded")
            except Exception as e:
                print(f"   ⚠️ Could not load sentiment analyzer: {e}")
            
            # 3. Text classification using DistilBERT
            try:
                print("   • Loading DistilBERT model...")
                model_name = "distilbert-base-uncased"
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.transformer_model = AutoModelForSequenceClassification.from_pretrained(
                    model_name,
                    num_labels=2
                )
                print("   ✅ DistilBERT model loaded")
            except Exception as e:
                print(f"   ⚠️ Could not load DistilBERT: {e}")
            
            print("✅ Pretrained models initialization complete!")
        except Exception as e:
            print(f"❌ Error initializing pretrained models: {e}")
    
    def load_intents(self):
        """Load intents from the JSON file"""
        try:
            with open('intents.json', 'r', encoding='utf-8') as file:
                self.intents = json.load(file)
        except FileNotFoundError:
            print("intents.json file not found!")
            return False
        return True
    
    def preprocess_data(self):
        """Preprocess the intents data for training"""
        for intent in self.intents['intents']:
            for pattern in intent['patterns']:
                # Tokenize each word
                word_list = nltk.word_tokenize(pattern)
                self.words.extend(word_list)
                # Add documents in the corpus
                self.documents.append((word_list, intent['tag']))
                # Add to our classes list
                if intent['tag'] not in self.classes:
                    self.classes.append(intent['tag'])
        
        # Lemmatize and lower each word and remove duplicates
        self.words = [self.lemmatizer.lemmatize(w.lower()) for w in self.words if w not in self.ignore_letters]
        self.words = sorted(list(set(self.words)))
        
        # Sort classes
        self.classes = sorted(list(set(self.classes)))
        
        print(f"Documents: {len(self.documents)}")
        print(f"Classes: {len(self.classes)} - {self.classes}")
        print(f"Unique lemmatized words: {len(self.words)} - {self.words}")
        
        # Build common words dictionary for spell correction
        self.build_common_words_dictionary()
    
    def create_training_data(self):
        """Create training data"""
        training = []
        output_empty = [0] * len(self.classes)
        
        for doc in self.documents:
            bag = []
            pattern_words = doc[0]
            pattern_words = [self.lemmatizer.lemmatize(word.lower()) for word in pattern_words]
            
            for word in self.words:
                bag.append(1) if word in pattern_words else bag.append(0)
            
            output_row = list(output_empty)
            output_row[self.classes.index(doc[1])] = 1
            training.append([bag, output_row])
        
        random.shuffle(training)
        training = np.array(training, dtype=object)
        
        train_x = list(training[:, 0])
        train_y = list(training[:, 1])
        
        return np.array(train_x), np.array(train_y)
    
    def build_model(self, train_x, train_y):
        """Build and train the neural network model"""
        model = Sequential()
        model.add(Dense(128, input_shape=(len(train_x[0]),), activation='relu'))
        model.add(Dropout(0.5))
        model.add(Dense(64, activation='relu'))
        model.add(Dropout(0.5))
        model.add(Dense(len(train_y[0]), activation='softmax'))
        
        sgd = SGD(learning_rate=0.01, decay=1e-6, momentum=0.9, nesterov=True)
        model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])
        
        # Train the model
        hist = model.fit(train_x, train_y, epochs=200, batch_size=5, verbose=1)
        
        return model
    
    def save_model_data(self):
        """Save the model and preprocessed data"""
        self.model.save('chatbot_model.h5')
        pickle.dump(self.words, open('words.pkl', 'wb'))
        pickle.dump(self.classes, open('classes.pkl', 'wb'))
        print("Model and data saved successfully!")
    
    def load_model_data(self):
        """Load the saved model and preprocessed data"""
        try:
            # Try to load the new advanced model first
            if os.path.exists('bkbiet_chatbot_model.h5'):
                try:
                    # Try standard load first
                    self.model = load_model('bkbiet_chatbot_model.h5')
                except Exception as load_error:
                    # If standard load fails, try with custom_objects
                    print(f"⚠️ Standard model load failed: {load_error}")
                    print("   Attempting alternative load method...")
                    try:
                        self.model = load_model('bkbiet_chatbot_model.h5', compile=False)
                        print("   ✅ Model loaded with compile=False")
                    except:
                        print("   ❌ All load attempts failed. Model will be None.")
                        self.model = None
                        return False
                
                if self.model is not None:
                    self.words = pickle.load(open('chatbot_words.pkl', 'rb'))
                    self.classes = pickle.load(open('chatbot_classes.pkl', 'rb'))
                    self.vectorizer = pickle.load(open('tfidf_vectorizer.pkl', 'rb'))
                    print("Loaded advanced trained model")
                    return True
                    
            # Fallback to basic model
            elif os.path.exists('chatbot_model.h5'):
                try:
                    self.model = load_model('chatbot_model.h5', compile=False)
                except:
                    self.model = None
                    return False
                
                if self.model is not None:
                    self.words = pickle.load(open('words.pkl', 'rb'))
                    self.classes = pickle.load(open('classes.pkl', 'rb'))
                    if os.path.exists('tfidf_vectorizer.pkl'):
                        self.vectorizer = pickle.load(open('tfidf_vectorizer.pkl', 'rb'))
                    print("Loaded basic model")
                    return True
            else:
                return False
        except Exception as e:
            print(f"Error loading model: {e}")
            print("⚠️ Model loading failed. Chatbot will use local fallbacks (fuzzy matching).")
            self.model = None
            return False
    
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
        
        # Additional synonyms and common typos for robust correction
        synonyms_typos = [
            # admissions
            'admission','admissions','admsn','admision','apply','eligibility','reap','direct',
            # placements
            'placement','placements','plcmnt','package','packages','highest','average',
            # canteen and food
            'canteen','cafeteria','mess','dining','food','oyes','mart',
            # hostel
            'hostel','hotel','hotal','hostal','hostle','accommodation','rules','timings','regulations',
            # website and links
            'website','webiste','wbsite','site','link','links','official',
            # contact and location
            'contact','phone','email','address','location','map','directions','cell',
            # locations and facilities
            'university','admission','gym','library',
            # accreditation and affiliation
            'naac','aicte','nba','affiliation','btu',
            # academics
            'syllabus','curriculum','prospectus','registration'
        ]
        
        # Combine all words
        self.common_words = list(set(college_terms + common_words + synonyms_typos + self.words))
        print(f"Built spell correction dictionary with {len(self.common_words)} words")
    
    def advanced_fuzzy_correction(self, word, candidates):
        """Advanced fuzzy matching with multiple algorithms"""
        scores = {}
        
        # Multiple fuzzy algorithms for better accuracy
        algorithms = [
            ('ratio', fuzz.ratio),
            ('partial_ratio', fuzz.partial_ratio),
            ('token_sort_ratio', fuzz.token_sort_ratio),
            ('token_set_ratio', fuzz.token_set_ratio)
        ]
        
        for name, algorithm in algorithms:
            matches = process.extract(word, candidates, scorer=algorithm, limit=3)
            for match, score in matches:
                if match not in scores:
                    scores[match] = []
                scores[match].append(score)
        
        # Calculate weighted average scores
        final_scores = {}
        for match, score_list in scores.items():
            # Weight: ratio=40%, partial=30%, token_sort=20%, token_set=10%
            weights = [0.4, 0.3, 0.2, 0.1][:len(score_list)]
            weighted_score = sum(s * w for s, w in zip(score_list, weights)) / sum(weights)
            final_scores[match] = weighted_score
        
        # Return best match
        if final_scores:
            best_match = max(final_scores.items(), key=lambda x: x[1])
            return best_match
        return None, 0

    def correct_spelling(self, text):
        """Enhanced spell correction with advanced fuzzy matching"""
        words = text.lower().split()
        corrected_words = []
        corrections_made = []
        
        # BKBIET-specific terms that should never be corrected
        protected_terms = {
            'bkbiet', 'naac', 'aicte', 'btu', 'nba', 'reap', 'jee', 'gate',
            'cse', 'ece', 'eee', 'vlsi', 'ai', 'ds', 'it', 'pilani', 'rajasthan',
            # fee categories and semester tokens
            'sfs', 'tfws', 'leep', 'sem', 'semester'
        }
        
        for word in words:
            # Skip very short words, numbers, and protected terms
            clean_word = re.sub(r'[^\w]', '', word.lower())
            
            if len(clean_word) <= 2 or clean_word.isdigit() or clean_word in protected_terms:
                corrected_words.append(word)
                continue
            
            # Check if word exists in vocabulary
            if clean_word in self.common_words:
                corrected_words.append(word)
                continue
            
            # Advanced fuzzy matching
            best_match, score = self.advanced_fuzzy_correction(clean_word, self.common_words)
            
            # Dynamic threshold based on word length
            dynamic_threshold = max(60, min(85, 70 + (len(clean_word) - 4) * 3))
            
            if best_match and score >= dynamic_threshold:
                # Preserve original case and punctuation
                corrected_word = word.replace(clean_word, best_match)
                corrected_words.append(corrected_word)
                corrections_made.append(f"{clean_word} → {best_match} ({score:.1f}%)")
            else:
                # Keep original if no good match
                corrected_words.append(word)
        
        corrected_text = ' '.join(corrected_words)
        
        # Enhanced logging
        if corrections_made:
            print(f"Spell corrections: {', '.join(corrections_made)}")
        
        return corrected_text, corrections_made
    
    def preprocess_user_input(self, user_input):
        """Preprocess user input with spell correction and normalization"""
        # Basic cleaning
        text = user_input.strip()
        
        # Apply spell correction
        corrected_text, corrections = self.correct_spelling(text)
        
        # Additional normalization
        corrected_text = re.sub(r'\s+', ' ', corrected_text)  # Multiple spaces to single
        corrected_text = corrected_text.strip()
        
        return corrected_text, corrections
    
    def clean_up_sentence(self, sentence):
        """Tokenize and lemmatize the sentence"""
        sentence_words = nltk.word_tokenize(sentence)
        sentence_words = [self.lemmatizer.lemmatize(word.lower()) for word in sentence_words]
        return sentence_words
    
    def bag_of_words(self, sentence):
        """Create bag of words array"""
        # Use the TF-IDF vectorizer if it exists
        if self.vectorizer:
            return self.vectorizer.transform([sentence]).toarray()
        # Fallback to simple BoW if vectorizer is not loaded
        sentence_words = self.clean_up_sentence(sentence)
        bag = [1 if word in sentence_words else 0 for word in self.words]
        return np.array([bag])
    
    def predict_class(self, sentence):
        """Predict the intent class"""
        # Check if model exists before trying to predict
        if self.model is None:
            print("⚠️ Model not loaded. Using fallback mechanism.")
            return []
        
        try:
            bow = self.bag_of_words(sentence)
            res = self.model.predict(bow)[0]
            ERROR_THRESHOLD = 0.25
            results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]
            
            results.sort(key=lambda x: x[1], reverse=True)
            return_list = []
            for r in results:
                return_list.append({'intent': self.classes[r[0]], 'probability': str(r[1])})
            return return_list
        except Exception as e:
            print(f"⚠️ Error in predict_class: {e}")
            return []
    
    def get_response_from_intents(self, intents_list):
        """Get response from intents"""
        if not intents_list:
            return "I'm sorry, I didn't understand that. Could you please rephrase?"
        
        tag = intents_list[0]['intent']
        list_of_intents = self.intents['intents']
        
        for i in list_of_intents:
            if i['tag'] == tag:
                result = random.choice(i['responses'])
                return result
        
        return "I'm sorry, I didn't understand that. Could you please rephrase?"
    
    def check_for_fees_query(self, message):
        """Check if the message is asking about fees and return a context-specific response from JSON."""
        message_lower = message.lower()
        fee_keywords = ['fee', 'fees', 'cost', 'price', 'tuition', 'expense', 'money', 'payment', 'structure', 'charge', 'charges']
        hostel_terms = ['hostel', 'hotel', 'hotal', 'hostal', 'hostle']
        facility_terms = ['facilities', 'facility', 'amenities', 'rooms', 'accommodation']

        # A query is about fees if it contains a fee keyword, OR if it contains both a category/semester keyword and no conflicting keywords like 'syllabus'.
        has_fee_kw = any(keyword in message_lower for keyword in fee_keywords)
        has_sem_kw = bool(re.search(r'\b(\d+)(st|nd|rd|th)?\s*(?:sem|semester)\b', message_lower) or
                           re.search(r'\b(?:sem|semester)\s*-?\s*(\d+)(st|nd|rd|th)?\b', message_lower) or
                           re.search(r'\bsem(?:ester)?(\d+)\b', message_lower) or
                           re.search(r'\b(sem|semester)\b', message_lower))
        has_category_kw = bool(re.search(r'\b(sfs|tfws|leep)\b', message_lower))

        # If it's not a fee query, exit immediately.
        # Only trigger on explicit fee keywords OR when semester/category is combined with fee context
        if not has_fee_kw:
            # Allow if it's a clear fee context like "1st sem fees" or "tfws cost"
            if not (has_sem_kw and any(kw in message_lower for kw in ['fee', 'cost', 'price', 'charge', 'payment'])):
                if not (has_category_kw and any(kw in message_lower for kw in ['fee', 'cost', 'price', 'charge', 'payment'])):
                    return None
        
        # Avoid syllabus queries
        if 'syllabus' in message_lower:
            return None

        # Avoid intercepting non-fee hostel facility questions
        is_hostel_term = any(term in message_lower for term in hostel_terms)
        if is_hostel_term and any(term in message_lower for term in facility_terms):
            return None

        try:
            with open('fees_data.json', 'r', encoding='utf-8') as file:
                fees_data = json.load(file)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"Error reading fees_data.json: {e}")
            return "I'm having trouble accessing the current fee information. Please contact the admission office for the latest fee structure."

        is_hostel_query = is_hostel_term
        is_academic_query = any(k in message_lower for k in ['academic', 'btech', 'mtech', 'm.tech', 'course', 'semester', 'sem', 'sfs', 'tfws', 'leep'])

        # If it's clearly an M.Tech-only query, return only M.Tech fees
        mtech_terms = ['mtech', 'm.tech', 'm tech', 'mtch']
        is_mtech_only = any(t in message_lower for t in mtech_terms) and not any(
            t in message_lower for t in ['btech', 'sfs', 'tfws', 'leep']
        )
        if is_mtech_only:
            mtech = fees_data.get('mtech_fees', {}).get('cse_vlsi')
            if mtech:
                lines = [
                    f"🎓 **{mtech.get('name', 'M.Tech')}:**",
                    f"   • 2nd/3rd Semester: ₹{mtech.get('second_third_sem', 0):,}",
                    f"\n📅 *Last updated: {fees_data.get('last_updated', 'N/A')}*",
                    "💡 *Note: Fees are subject to change. Contact admission office for latest information.*"
                ]
                return "\n".join(lines)

        response_parts = []

        def format_academic_fees(data, category_filter=None, semester_filter=None):
            """Formats academic fee information with optional filters."""
            academic_response = []
            btech_fees = data.get('btech_fees', {})
            mtech_fees = data.get('mtech_fees', {})

            categories = {
                'sfs': btech_fees.get('sfs_leep_branches'),
                'leep': btech_fees.get('sfs_leep_branches'),
                'tfws': btech_fees.get('tfws_branches')
            }

            sem_map = {
                '1st': 'first_sem', '1': 'first_sem',
                '2nd': 'second_third_sem', '2': 'second_third_sem',
                '3rd': 'second_third_sem', '3': 'second_third_sem',
                '4th': 'fourth_fifth_sem', '4': 'fourth_fifth_sem',
                '5th': 'fourth_fifth_sem', '5': 'fourth_fifth_sem',
                '6th': 'sixth_seventh_sem', '6': 'sixth_seventh_sem',
                '7th': 'sixth_seventh_sem', '7': 'sixth_seventh_sem',
                '8th': 'eighth_sem', '8': 'eighth_sem'
            }
            sem_key = sem_map.get(semester_filter)

            if category_filter and sem_key and categories.get(category_filter):
                cat_data = categories[category_filter]
                # Map SFS/LEEP 8th semester to the correct key
                sem_key_use = 'eighth_sem_leep' if (category_filter in ['sfs', 'leep'] and sem_key == 'eighth_sem') else sem_key
                fee = cat_data.get(sem_key_use)
                if fee:
                    return f"The {semester_filter} semester fee for B.Tech {category_filter.upper()} is ₹{fee:,}."

            if not category_filter or category_filter in ['sfs', 'leep']:
                sfs_leep = btech_fees.get('sfs_leep_branches')
                if sfs_leep:
                    academic_response.append(f"🎓 **B.Tech {sfs_leep['name']}:**")
                    academic_response.append(f"   • 1st Semester: ₹{sfs_leep.get('first_sem', 0):,}")
                    academic_response.append(f"   • 2nd/3rd Semester: ₹{sfs_leep.get('second_third_sem', 0):,}")
                    academic_response.append(f"   • 4th/5th Semester: ₹{sfs_leep.get('fourth_fifth_sem', 0):,}")
                    academic_response.append(f"   • 6th/7th Semester: ₹{sfs_leep.get('sixth_seventh_sem', 0):,}")
                    academic_response.append(f"   • 8th Semester (LEEP): ₹{sfs_leep.get('eighth_sem_leep', 0):,}")

            if not category_filter or category_filter == 'tfws':
                tfws = btech_fees.get('tfws_branches')
                if tfws:
                    academic_response.append(f"🎓 **B.Tech {tfws['name']}:**")
                    academic_response.append(f"   • 1st Semester: ₹{tfws.get('first_sem', 0):,}")
                    academic_response.append(f"   • 2nd/3rd Semester: ₹{tfws.get('second_third_sem', 0):,}")
                    academic_response.append(f"   • 4th/5th Semester: ₹{tfws.get('fourth_fifth_sem', 0):,}")
                    academic_response.append(f"   • 6th/7th Semester: ₹{tfws.get('sixth_seventh_sem', 0):,}")
                    academic_response.append(f"   • 8th Semester: ₹{tfws.get('eighth_sem', 0):,}")
            
            mtech = mtech_fees.get('cse_vlsi')
            if mtech and not category_filter:
                academic_response.append(f"🎓 **{mtech['name']}:**")
                academic_response.append(f"   • 2nd/3rd Semester: ₹{mtech.get('second_third_sem', 0):,}")

            return "\n".join(academic_response)

        def format_hostel_fees(data):
            """Formats hostel fee information."""
            hostel_fees = data.get('hostel_fees', {})
            if not hostel_fees:
                return ""
            response = ["🏠 **Hostel Fees (Annual per student):**"]
            response.append(f"   • Single Sharing: ₹{hostel_fees.get('single_sharing', 0):,}")
            response.append(f"   • Double Sharing: ₹{hostel_fees.get('double_sharing', 0):,}")
            response.append(f"   • Triple Sharing: ₹{hostel_fees.get('triple_sharing', 0):,}")
            response.append(f"   • {hostel_fees.get('description', '')}")
            return "\n".join(response)

        # Capture one or more categories if present (e.g., 'sfs and tfws')
        category_matches = re.findall(r'\b(sfs|tfws|leep)\b', message_lower)

        # Support multiple semester patterns: '3rd sem', 'sem 3', 'semester-3', 'sem3', 'third sem'
        semester_match = re.search(r'\b(\d+)(st|nd|rd|th)?\s*(?:sem|semester)\b', message_lower)
        if not semester_match:
            semester_match = re.search(r'\b(?:sem|semester)\s*-?\s*(\d+)(st|nd|rd|th)?\b', message_lower)
        if not semester_match:
            semester_match = re.search(r'\bsem(?:ester)?(\d+)\b', message_lower)

        specific_categories = list(dict.fromkeys(category_matches))  # unique, preserve order
        specific_semester = semester_match.group(1) if semester_match else None

        # Ordinal words to number mapping
        if not specific_semester:
            ordinals = {
                'first': '1', 'second': '2', 'third': '3', 'fourth': '4',
                'fifth': '5', 'sixth': '6', 'seventh': '7', 'eighth': '8'
            }
            for word, num in ordinals.items():
                if re.search(rf'\b{word}\b\s*(?:sem|semester)?', message_lower):
                    specific_semester = num
                    break

        # Category-only queries like 'tfws fees'
        if specific_categories and not specific_semester:
            # If multiple categories mentioned, concatenate their sections
            parts = [format_academic_fees(fees_data, category_filter=cat) for cat in specific_categories]
            return "\n".join([p for p in parts if p])

        # Category + specific semester queries like '3rd sem sfs' or '3rd sem sfs and tfws'
        if specific_semester and specific_categories:
            lines = ["🎓 B.Tech Semester Fees:"]
            # Sem key mapping aligns with format_academic_fees logic
            sem_map = {
                '1': 'first_sem',
                '2': 'second_third_sem',
                '3': 'second_third_sem',
                '4': 'fourth_fifth_sem',
                '5': 'fourth_fifth_sem',
                '6': 'sixth_seventh_sem',
                '7': 'sixth_seventh_sem',
                '8': 'eighth_sem'
            }
            sem_key = sem_map.get(specific_semester)
            btech_fees = fees_data.get('btech_fees', {})
            for cat in specific_categories:
                cat_data = btech_fees.get('sfs_leep_branches' if cat in ['sfs', 'leep'] else 'tfws_branches', {})
                key_use = 'eighth_sem_leep' if (cat in ['sfs', 'leep'] and sem_key == 'eighth_sem') else sem_key
                fee_val = cat_data.get(key_use)
                if fee_val is not None:
                    lines.append(f"   • {cat.upper()} {specific_semester} Sem: ₹{fee_val:,}")
            return "\n".join(lines)

        # Semester-only queries like '3rd sem fees' (no explicit category): return both SFS/LEEP and TFWS
        if specific_semester and not specific_categories:
            lines = [f"🎓 B.Tech {specific_semester} Semester Fees:"]
            sem_map = {
                '1': 'first_sem',
                '2': 'second_third_sem',
                '3': 'second_third_sem',
                '4': 'fourth_fifth_sem',
                '5': 'fourth_fifth_sem',
                '6': 'sixth_seventh_sem',
                '7': 'sixth_seventh_sem',
                '8': 'eighth_sem'
            }
            sem_key = sem_map.get(specific_semester)
            btech_fees = fees_data.get('btech_fees', {})
            sfs_leep = btech_fees.get('sfs_leep_branches', {})
            tfws = btech_fees.get('tfws_branches', {})
            sfs_key = 'eighth_sem_leep' if sem_key == 'eighth_sem' else sem_key
            sfs_val = sfs_leep.get(sfs_key)
            tfws_val = tfws.get(sem_key)
            if sfs_val is not None:
                lines.append(f"   • SFS/LEEP: ₹{sfs_val:,}")
            if tfws_val is not None:
                lines.append(f"   • TFWS: ₹{tfws_val:,}")
            return "\n".join(lines)

        if is_hostel_query and not is_academic_query:
            response_parts.append(format_hostel_fees(fees_data))
        elif is_academic_query and not is_hostel_query:
            response_parts.append(format_academic_fees(fees_data))
        else:  # General fee query
            response_parts.append("💰 **BKBIET Official Fee Structure:**")
            response_parts.append(format_academic_fees(fees_data))
            response_parts.append("\n" + format_hostel_fees(fees_data))

        response_parts.append(f"\n📅 *Last updated: {fees_data.get('last_updated', 'N/A')}*")
        response_parts.append("💡 *Note: Fees are subject to change. Contact admission office for latest information.*")

        return "\n".join(filter(None, response_parts))
    
    def get_general_response(self, message):
        """Handle general conversations with predefined responses"""
        message_lower = message.lower()
        
        # Greeting responses
        if any(word in message_lower for word in ['how are you', 'how do you do', 'how are things', 'how are']):
            responses = [
                "I'm doing great! How can I help you with BKBIET information today?",
                "I'm fine, thank you! What would you like to know about our college?",
                "I'm doing well! Ready to assist you with any BKBIET queries."
            ]
            return random.choice(responses)
        
        # Weather/time responses
        elif any(word in message_lower for word in ['weather', 'time', 'date']):
            return "I focus on BKBIET college information. Is there anything specific about the college you'd like to know?"
        
        # Compliment responses
        elif any(word in message_lower for word in ['smart', 'intelligent', 'clever', 'good bot', 'good', 'great', 'nice', 'awesome', 'amazing', 'thanks', 'thank you']):
            responses = [
                "Thank you! I'm here to help you with all BKBIET information. What would you like to know?",
                "I appreciate that! How can I assist you with college queries today?",
                "Thanks! I'm designed to provide the best BKBIET information. What can I help you with?"
            ]
            return random.choice(responses)
        
        # Default response for unrecognized general queries
        return None
    
    def keyword_intent_router(self, message):
        """Rule-based router that maps common keywords to known intent tags."""
        text = message.lower()
        
        def respond_tag(tag):
            return self.get_response_from_intents([{'intent': tag, 'probability': '1.0'}])
        
        # --- Simple Greetings & Common Questions (Priority 1) ---
        if text in ['hello', 'hi', 'hey', 'heyy', 'whats up', 'whatsup', 'what\'s up']:
            return respond_tag('greeting')
        if any(k in text for k in ['how are you', 'how are ya', 'how u doing', 'how\'re you']):
            return respond_tag('how_are_you')
        
        # --- Acknowledgments (ok, cool, nice, etc.) ---
        if text in ['ok', 'okay', 'cool', 'nice', 'great', 'awesome', 'perfect', 'alright', 'fine', 'good']:
            return respond_tag('acknowledgment')
        if any(k in text for k in ['got it', 'understood', 'i see', 'makes sense']):
            return respond_tag('acknowledgment')
        
        # --- Vision & Mission (High Priority) ---
        if text in ['vision', 'vission'] or 'vision of bkbiet' in text or 'college vision' in text:
            return respond_tag('vision')
        if text in ['mission', 'mision'] or 'mission of bkbiet' in text or 'college mission' in text:
            return respond_tag('mission')
        if any(k in text for k in ['vision and mission', 'mission and vision', 'both vision and mission']):
            return respond_tag('vision_mission')
        if text in ['bye', 'goodbye', 'see you', 'see ya', 'cya', 'gtg', 'talk later']:
            return respond_tag('goodbye')
        if any(k in text for k in ['who are you', 'who is this', 'what are you', 'who am i talking to', 'what am i chatting to']):
            return respond_tag('name')
        if any(k in text for k in ['who made you', 'who created you', 'who designed you', 'who are your creators', 'who are your developers']):
            return respond_tag('creator')
        if any(k in text for k in ['purpose', 'why do you exist']):
            return respond_tag('purpose')
        
        # --- High-Priority Faculty & Staff Shortcuts ---
        # This block runs first to catch specific names and prevent misclassification.
        faculty_shortcuts = {
            'sanjeev_sultania': ['sanjeev sultania'],
            'yk_gupta': ['yk gupta', 'y.k. gupta', 'yogesh kumar gupta'],
            'principal': ['principal', 'anil kumar sharma'],
            'director': ['director', 'bijay kumar rout'],
            'hasibur_rahaman': ['hasibur rahaman'], # Added for the bug you found
            'nimish_kumar': ['nimish kumar'],
            'sonam_mittal': ['sonam mittal'],
            'monika_sharma': ['monika sharma'],
            'anil_datika': ['anil datika'],
            'smita_pareek': ['smita pareek'],
            'rajesh_singh_shekhawat': ['rajesh singh shekhawat'],
            'vikas_kumar': ['vikas kumar'],
            'santosh_jangid': ['santosh jangid']
        }
        for tag, keywords in faculty_shortcuts.items():
            if any(keyword in text for keyword in keywords):
                return respond_tag(tag)

        # --- General Faculty Query ---
        if any(k in text for k in ['faculty', 'teachers', 'professors', 'hod']):
            return None

        # Specific locations (prioritize before generic facility routing)
        if any(k in text for k in ['where is', 'address', 'location']) and ('bkbiet' in text or 'college' in text):
            return respond_tag('location')
        if 'university cell' in text:
            return respond_tag('specific_location_university')
        if 'admission cell' in text:
            return respond_tag('specific_location_admission')
        if 'where is canteen' in text or ('canteen' in text and 'location' in text):
            return respond_tag('specific_location_canteen')
        if 'where is library' in text or ('library' in text and 'location' in text):
            return respond_tag('specific_location_library')
        if 'where is gym' in text or ('gym' in text and 'location' in text):
            return respond_tag('specific_location_gym')
        
        # Admissions
        if any(k in text for k in ['admission', 'admissions', 'reap', 'eligibility', 'apply']):
            return respond_tag('admission')
        
        # Facilities
        if any(k in text for k in ['facilities', 'facility', 'amenities']):
            return respond_tag('facilities')

        # Placements
        if any(k in text for k in ['placement', 'placements', 'package', 'highest package', 'average package']):
            return respond_tag('placement')
        
        # Official links / website
        if any(k in text for k in ['website', 'web site', 'official website', 'official link', 'links', 'link', 'site']):
            return respond_tag('official_links')
        
        # Hostel facilities/rules/life (non-fee)
        if 'hostel' in text or any(k in text for k in ['hostal', 'hostle', 'hotal', 'hotel']):
            if any(k in text for k in ['rule', 'rules', 'timing', 'timings', 'regulation', 'regulations']):
                return respond_tag('hostel_rules')
            if 'life' in text:
                return respond_tag('hostel_life')
            return respond_tag('hostel')
        
        # Canteen / Mess (generic)
        if any(k in text for k in ['canteen', 'cafeteria', 'mess', 'dining', 'food']):
            if 'hostel' in text and 'mess' in text:
                return respond_tag('canteen_mess')
            return respond_tag('canteen_facilities')
        
        # Library (generic)
        if 'library' in text:
            return respond_tag('library')
        
        # Contact and addresses
        if any(k in text for k in ['contact', 'phone', 'email', 'call', 'number']) or 'department contact' in text or 'hod contact' in text:
            return respond_tag('contact_departments')
        
        # Accreditation and affiliation
        if any(k in text for k in ['naac', 'aicte', 'nba']):
            return respond_tag('accreditation_short')
        if any(k in text for k in ['affiliation', 'affiliated', 'btu']):
            return respond_tag('affiliation')
        
        # Tech stack
        if any(k in text for k in ['tech stack', 'technology stack', 'technologies', 'how are you built', 'what are you made of']):
            return respond_tag('tech_stack')
        
        # Syllabus (no external fallback)
        if 'syllabus' in text or 'curriculum' in text:
            return None
        
        # Courses overview
        if 'course' in text or 'courses' in text or 'departments' in text or 'branches' in text:
            return respond_tag('course')

        # Campus blocks
        if 'block' in text or 'blocks' in text:
            return respond_tag('campus_blocks')

        # Student life
        if 'weekend' in text:
            return respond_tag('weekend_life')
        if 'weekday' in text or 'weekdays' in text:
            return respond_tag('day_in_life')
        if 'life at bkbiet' in text or ('life' in text and ('bkbiet' in text or 'college' in text or 'campus' in text)):
            return respond_tag('student_life')

        # Sports & gym
        if 'where is sports complex' in text:
            return respond_tag('facility_locations')
        if any(re.search(r'\b'+kw+r'\b', text) for kw in ['sports complex', 'sports facilities', 'sports', 'games']):
            return respond_tag('sports_extracurricular')
        if any(re.search(r'\b'+kw+r'\b', text) for kw in ['gym', 'gymnasium', 'fitness', 'workout']):
            return respond_tag('sports_extracurricular')

        # Recruitment (Teacher/Staff)
        if any(k in text for k in ['recruitment', 'job opening', 'faculty position', 'teaching job', 'staff recruitment', 'career opportunities']):
            return respond_tag('recruitments_2025')

        # Research & Projects (Teacher/Student)
        if any(k in text for k in ['research', 'project', 'innovation', 'thesis', 'dissertation', 'funding', 'collaboration', 'research areas']):
            return respond_tag('research_projects')

        # College Quality (High priority to answer opinion-based questions correctly)
        if any(k in text for k in ['is bkbiet good', 'how is bkbiet', 'college quality', 'college ranking', 'college reputation']):
            return respond_tag('college_quality')

        # Principal typo handling
        if re.search(r'\bprincpal\b', text):
            return respond_tag('principal')

        # About college / BKBIET (This is now a lower-priority fallback)
        if 'bkbiet' in text or 'bk birla' in text:
            return respond_tag('about_bkbiet')
        if 'about' in text and 'college' in text:
            return respond_tag('about_college')

        # Short branch keywords (avoid over-triggering by requiring exact token and short length)
        if len(text) <= 6:
            pass

        return None
    
    def fuzzy_intent_matching(self, message):
        """Enhanced fuzzy matching for direct intent recognition"""
        if not self.intents:
            return None
            
        message_lower = message.lower()
        best_matches = []
        
        # Check against all intent patterns with fuzzy matching
        for intent in self.intents['intents']:
            if 'patterns' not in intent or 'tag' not in intent:
                continue
                
            for pattern in intent['patterns']:
                if isinstance(pattern, str):
                    # Multiple fuzzy scores
                    ratio_score = fuzz.ratio(message_lower, pattern.lower())
                    partial_score = fuzz.partial_ratio(message_lower, pattern.lower())
                    token_score = fuzz.token_sort_ratio(message_lower, pattern.lower())
                    
                    # Weighted average
                    combined_score = (ratio_score * 0.4 + partial_score * 0.3 + token_score * 0.3)
                    
                    if combined_score >= 60:  # Lowered threshold to catch more matches
                        best_matches.append((intent['tag'], combined_score, pattern))
        
        # Return best match if found
        if best_matches:
            best_matches.sort(key=lambda x: x[1], reverse=True)
            tag, score, pattern = best_matches[0]
            print(f"✅ Fuzzy match: '{message}' → '{pattern}' ({score:.1f}%)")
            return self.get_response_from_intents([{'intent': tag, 'probability': str(score/100)}])
        
        return None


    def get_response(self, message):
        """Enhanced response system with multiple fallback layers and multi-query support"""
        # Apply spell correction to user input
        corrected_message, corrections = self.preprocess_user_input(message)
        
        # Check if message contains multiple queries (using 'and', 'also', 'plus')
        multi_query_keywords = [' and ', ' also ', ' plus ', ', ']
        has_multiple = any(kw in corrected_message.lower() for kw in multi_query_keywords)
        
        if has_multiple:
            # Try to split and handle multiple queries
            responses = []
            
            # Split by common separators
            parts = corrected_message.lower()
            for sep in [' and ', ' also ', ' plus ']:
                parts = parts.replace(sep, '|||')
            
            queries = [q.strip() for q in parts.split('|||') if q.strip()]
            
            # Process each query
            for query in queries[:3]:  # Limit to 3 queries max
                response = self._get_single_response(query)
                if response and "I'm sorry, I didn't understand" not in response:
                    responses.append(response)
            
            # Return combined responses if we got multiple valid answers
            if len(responses) > 1:
                return "\n\n---\n\n".join(responses)
        
        # Single query processing
        return self._get_single_response(corrected_message)
    
    def _get_single_response(self, message):
        """Process a single query"""
        base_response = None

        # Step 1: Get the best possible response from the local models
        # The order of these checks is important for accuracy and speed.
        if not base_response:
            base_response = self.check_for_fees_query(message)
        if not base_response:
            base_response = self.keyword_intent_router(message)
        if not base_response:
            base_response = self.get_general_response(message)
        # Use the primary ML model before falling back to fuzzy matching
        if not base_response:
            try:
                intents_list = self.predict_class(message)
                base_response = self.get_response_from_intents(intents_list)
            except Exception as e:
                print(f"Error in NLP processing: {e}")
                base_response = None
        if not base_response:
            base_response = self.fuzzy_intent_matching(message)

        # Step 2: If we found a local answer, return it directly
        if base_response:
            return base_response
        
        # Step 3: Check for incomplete queries and provide helpful clarification
        clarification = self.get_clarification_for_incomplete_query(message)
        if clarification:
            return clarification
        
        # Step 4: Use smart local fallback when no answer is found
        return self.get_smart_fallback_response(message)
    
    def get_clarification_for_incomplete_query(self, message):
        """Provide helpful clarification for incomplete queries"""
        message_lower = message.lower().strip()
        
        # Check for semester mentions without context
        sem_match = re.search(r'\b(\d+)(st|nd|rd|th)?\s*(?:sem|semester)\b', message_lower)
        if sem_match and len(message_lower.split()) <= 3:
            sem_num = sem_match.group(1)
            return f"📚 What would you like to know about {sem_num}{sem_match.group(2) or ''} semester?\n\nI can help you with:\n• Fees structure\n• Syllabus information\n• Exam schedule\n• Course details\n\nPlease ask me specifically, like:\n- '{sem_num}{sem_match.group(2) or ''} sem fees'\n- '{sem_num}{sem_match.group(2) or ''} sem syllabus'\n- 'Exam schedule for {sem_num}{sem_match.group(2) or ''} sem'"
        
        # Check for branch/category mentions without context
        branch_match = re.search(r'\b(cse|ece|ee|it|ai|ds|vlsi|mechanical|civil)\b', message_lower)
        if branch_match and len(message_lower.split()) <= 2:
            branch = branch_match.group(1).upper()
            return f"🎓 What would you like to know about {branch}?\n\nI can help you with:\n• Course details and subjects\n• Admission cutoff\n• Fees structure\n• Placement statistics\n• Faculty information\n\nPlease ask me specifically!"
        
        return None
    
    def analyze_sentiment(self, text):
        """Analyze user sentiment using pretrained model"""
        if not self.sentiment_analyzer:
            return None
        
        try:
            result = self.sentiment_analyzer(text[:512])  # Limit to 512 chars
            return result[0]['label'], result[0]['score']
        except Exception as e:
            print(f"⚠️ Sentiment analysis error: {e}")
            return None
    
    def detect_intent_with_zero_shot(self, message):
        """Use zero-shot classification for intent detection"""
        if not self.zero_shot_classifier:
            return None
        
        try:
            candidate_labels = [
                "asking about fees",
                "asking about admissions",
                "asking about courses",
                "asking about placements",
                "asking about facilities",
                "asking about location",
                "asking about hostel",
                "asking about contact",
                "greeting or social",
                "other"
            ]
            
            result = self.zero_shot_classifier(message, candidate_labels, multi_class=False)
            return result['labels'][0], result['scores'][0]
        except Exception as e:
            print(f"⚠️ Zero-shot classification error: {e}")
            return None
    
    def get_context_aware_response(self, message, previous_messages=None):
        """Generate response with awareness of conversation history"""
        if previous_messages is None:
            previous_messages = []
        
        # Build context from previous messages
        context = "\n".join([f"- {msg['role']}: {msg['text'][:100]}" for msg in previous_messages[-3:]])
        
        if context:
            enhanced_message = f"{message}\n\nPrevious context:\n{context}"
        else:
            enhanced_message = message
        
        return enhanced_message
        """Smart fallback with suggestions based on fuzzy matching"""
        # Final fallback when no match is found
        # Try to find similar topics
        topics = [
            'admission', 'course', 'fees', 'hostel', 'placement', 'contact',
            'facility', 'blocks', 'canteen', 'library', 'sports', 'life', 'website'
        ]
        
        best_topic = None
        best_score = 0
        
        for topic in topics:
            score = fuzz.partial_ratio(message.lower(), topic)
            if score > best_score:
                best_score = score
                best_topic = topic
        
        if best_topic and best_score > 50:
            return f"I think you're asking about {best_topic}. Could you please be more specific? For example, ask about '{best_topic} details' or '{best_topic} information'."
        
        return "I'm here to help you with BKBIET information. Could you please ask me about admissions, courses, facilities, or any other college-related topics?"
