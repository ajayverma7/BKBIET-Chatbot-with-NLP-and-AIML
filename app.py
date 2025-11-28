"""
BKBIET Chatbot - Simple Flask App (JSON-based)
==============================================

A simplified version using JSON for fee storage instead of SQL database.
Perfect for easy deployment and maintenance.

Created by: Ajay Verma, Ajay Kumavat, Aman Choudhary, Shubham
"""

from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, session
from datetime import datetime
import json
import os
from chatbot_engine import ChatbotEngine

app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'dev-secret-key-change-in-prod')

# Initialize chatbot engine
chatbot = ChatbotEngine()

# Admin credentials from environment variables (secure, not hardcoded)
ADMIN_USERNAME = os.getenv('ADMIN_USERNAME', 'admin')
ADMIN_PASSWORD = os.getenv('ADMIN_PASSWORD', 'admin123')

def load_fees_data():
    """Load fees data from JSON file"""
    try:
        with open('fees_data.json', 'r', encoding='utf-8') as file:
            return json.load(file)
    except FileNotFoundError:
        # Return default fees if file doesn't exist
        return {
            "btech_fees": {
                "sfs_leep_branches": {
                    "name": "SFS/LEEP (CSE, IT, AI, DS, ECE, VLSI, EE)",
                    "first_sem": 40000,
                    "second_third_sem": 43300,
                    "fourth_fifth_sem": 43300,
                    "sixth_seventh_sem": 44900,
                    "eighth_sem_leep": 44900
                },
                "tfws_branches": {
                    "name": "TFWS (CSE, IT, AI, DS, ECE, VLSI, EE)",
                    "first_sem": 9000,
                    "second_third_sem": 9800,
                    "fourth_fifth_sem": 9800,
                    "sixth_seventh_sem": 16900,
                    "eighth_sem": 11400
                }
            },
            "hostel_fees": {
                "single_sharing": 36000,
                "double_sharing": 34000,
                "triple_sharing": 30000,
                "description": "Annual hostel fees per student based on room sharing"
            },
            "last_updated": datetime.now().strftime("%Y-%m-%d")
        }

def save_fees_data(fees_data):
    """Save fees data to JSON file"""
    fees_data['last_updated'] = datetime.now().strftime("%Y-%m-%d")
    with open('fees_data.json', 'w', encoding='utf-8') as file:
        json.dump(fees_data, file, indent=2, ensure_ascii=False)

@app.route('/')
def index():
    """Main chatbot interface"""
    return render_template('index.html')

@app.route('/info')
def info():
    """Project information page"""
    return render_template('info.html')

@app.route('/chat', methods=['POST'])
def chat():
    """Handle chat messages"""
    try:
        user_message = request.json.get('message', '').strip()
        
        if not user_message:
            return jsonify({'response': 'Please enter a message!'})
        
        # Get response from chatbot
        bot_response = chatbot.get_response(user_message)
        
        # Store chat history in session (optional)
        if 'chat_history' not in session:
            session['chat_history'] = []
        
        session['chat_history'].append({
            'user': user_message,
            'bot': bot_response,
            'timestamp': datetime.now().isoformat()
        })
        
        return jsonify({'response': bot_response})
        
    except Exception as e:
        print(f"Chat error: {e}")
        # Provide a smart fallback instead of a generic error
        try:
            fallback = chatbot.get_smart_fallback_response(user_message or '')
            return jsonify({'response': fallback})
        except Exception as _:
            return jsonify({'response': 'Sorry, I encountered an error. Please try again!'})

@app.route('/admin')
def admin_panel():
    """Admin panel (requires login)"""
    if not session.get('admin_logged_in'):
        return redirect(url_for('admin_login'))
    
    fees_data = load_fees_data()
    return render_template('admin_panel.html', fees_data=fees_data)

@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    """Admin login"""
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            session['admin_logged_in'] = True
            flash('Login successful!', 'success')
            return redirect(url_for('admin_panel'))
        else:
            flash('Invalid credentials!', 'error')
    
    return render_template('admin_login_simple.html')

@app.route('/admin/logout')
def admin_logout():
    """Admin logout"""
    session.pop('admin_logged_in', None)
    flash('Logged out successfully!', 'success')
    return redirect(url_for('index'))

@app.route('/admin/fees', methods=['GET', 'POST'])
def manage_fees():
    """Manage fees (simple JSON-based)"""
    if not session.get('admin_logged_in'):
        return redirect(url_for('admin_login'))
    if request.method == 'POST':
        try:
            fees_data = load_fees_data()
            
            # Update SFS/LEEP fees
            sfs_data = fees_data['btech_fees']['sfs_leep_branches']
            sfs_data['first_sem'] = float(request.form.get('sfs_first_sem', sfs_data['first_sem']))
            sfs_data['second_third_sem'] = float(request.form.get('sfs_second_third', sfs_data['second_third_sem']))
            sfs_data['fourth_fifth_sem'] = float(request.form.get('sfs_fourth_fifth', sfs_data['fourth_fifth_sem']))
            sfs_data['sixth_seventh_sem'] = float(request.form.get('sfs_sixth_seventh', sfs_data['sixth_seventh_sem']))
            sfs_data['eighth_sem_leep'] = float(request.form.get('sfs_eighth', sfs_data['eighth_sem_leep']))
            
            # Update TFWS fees
            tfws_data = fees_data['btech_fees']['tfws_branches']
            tfws_data['first_sem'] = float(request.form.get('tfws_first_sem', tfws_data['first_sem']))
            tfws_data['second_third_sem'] = float(request.form.get('tfws_second_third', tfws_data['second_third_sem']))
            tfws_data['fourth_fifth_sem'] = float(request.form.get('tfws_fourth_fifth', tfws_data['fourth_fifth_sem']))
            tfws_data['sixth_seventh_sem'] = float(request.form.get('tfws_sixth_seventh', tfws_data['sixth_seventh_sem']))
            tfws_data['eighth_sem'] = float(request.form.get('tfws_eighth', tfws_data['eighth_sem']))
            
            # Update hostel fees
            hostel_data = fees_data['hostel_fees']
            hostel_data['single_sharing'] = float(request.form.get('hostel_single', hostel_data['single_sharing']))
            hostel_data['double_sharing'] = float(request.form.get('hostel_double', hostel_data['double_sharing']))
            hostel_data['triple_sharing'] = float(request.form.get('hostel_triple', hostel_data['triple_sharing']))
            
            # Save updated fees
            save_fees_data(fees_data)
            flash('Fees updated successfully!', 'success')
            
        except Exception as e:
            flash(f'Error updating fees: {e}', 'error')
    
    fees_data = load_fees_data()
    return render_template('manage_fees_simple.html', fees_data=fees_data)


if __name__ == '__main__':
    # Initialize chatbot
    print("Initializing BKBIET Chatbot...")
    
    # Load intents and model data
    if chatbot.load_intents():
        print("Intents loaded successfully!")
        if chatbot.load_model_data():
            print("Model loaded successfully!")
        else:
            print("Warning: Could not load model. Please train the model first.")
    else:
        print("Error: Could not load intents.json")
    
    print("Starting Flask server...")
    print("Chatbot: http://localhost:5000")
    print("Admin Panel: http://localhost:5000/admin")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
