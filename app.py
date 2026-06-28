# # app.py
import pandas as pd
import joblib
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash


app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
db = SQLAlchemy(app)

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(128))

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)


    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']

        if User.query.filter_by(username=username).first():
            flash('Username already exists')
            return redirect(url_for('register'))

        if User.query.filter_by(email=email).first():
            flash('Email already registered')
            return redirect(url_for('register'))

        user = User(username=username, email=email)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()

        flash('Registration successful')
        return redirect(url_for('login'))

    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = User.query.filter_by(username=username).first()

        if user and user.check_password(password):
            session['username'] = username
            return redirect(url_for('index'))
        
        flash('Invalid username or password')
        return redirect(url_for('login'))

    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('login'))

# # Load the saved model and preprocessors
model = joblib.load('uterine_cancer_model.joblib')
scaler = joblib.load('scaler.joblib')
race_encoder = joblib.load('race_encoder.joblib')
subtype_encoder = joblib.load('subtype_encoder.joblib')
tumor_encoder = joblib.load('tumor_encoder.joblib')

# Define the categories
RACE_CATEGORIES = [
    'American Indian or Alaska Native',
    'Asian',
    'Black or African American',
    'Native Hawaiian or Other Pacific Islander',
    'White'
]

SUBTYPES = [
    'UCEC_CN_HIGH',
    'UCEC_CN_LOW',
    'UCEC_MSI',
    'UCEC_POLE'
]

TUMOR_TYPES = [
    'Endometrioid',
    'Mixed Serous/Endometrioid',
    'Serous'
]

@app.route('/')
def home():
    return render_template('home.html') 
                        #  races=RACE_CATEGORIES,
                        #  subtypes=SUBTYPES,
                        #  tumor_types=TUMOR_TYPES)
@app.route('/index')
def index():
    return render_template('index.html',
                         races=RACE_CATEGORIES,
                         subtypes=SUBTYPES,
                         tumor_types=TUMOR_TYPES)
@app.route('/analysis')
def analysis():
    return render_template('visualition.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get values from the form
        mutation_count = float(request.form['mutation_count'])
        fraction_genome = float(request.form['fraction_genome'])
        diagnosis_age = float(request.form['diagnosis_age'])
        msi_mantis = float(request.form['msi_mantis'])
        msisensor = float(request.form['msisensor'])
        race = request.form['race']
        subtype = request.form['subtype']
        tumor_type = request.form['tumor_type']

        # Create a DataFrame with the input features
        numerical_features = np.array([[
            mutation_count,
            fraction_genome,
            diagnosis_age,
            msi_mantis,
            msisensor
        ]])

        # Scale numerical features
        scaled_numerical = scaler.transform(numerical_features)

        # Encode categorical features
        encoded_race = race_encoder.transform([race])[0]
        encoded_subtype = subtype_encoder.transform([subtype])[0]
        encoded_tumor = tumor_encoder.transform([tumor_type])[0]

        # Combine all features
        input_data = np.concatenate([
            scaled_numerical,
            [[encoded_race, encoded_subtype, encoded_tumor]]
        ], axis=1)

        # Make prediction
        prediction = model.predict(input_data)
        prediction_proba = model.predict_proba(input_data)
        print(prediction_proba)
        
        # Extract probabilities for "positive" (Class 1) prediction
        cancer_positive_probability = prediction_proba[0][0][1] * 100  # First output's positive class
        cancer_negative_probability = prediction_proba[0][0][0] * 100  # First output's negative class
        print( cancer_positive_probability)
        print( cancer_negative_probability)
        has_cancer = bool(prediction[0][0]) 
        confidence_score = cancer_positive_probability if has_cancer else cancer_negative_probability
        print(confidence_score)
        result = {
            'prediction': 'Positive for Uterine Cancer' if has_cancer else 'Negative for Uterine Cancer',
            'class': 'danger' if has_cancer else 'success',
            # 'confidence_score': f"{confidence_score:.2f}%"
            'confidence_score': f"{max(cancer_positive_probability, cancer_negative_probability):.2f}%"
        }

        return render_template('result.html', 
                             prediction=result,
                             cancer_positive_probability=f"{cancer_positive_probability:.2f}",
                             cancer_negative_probability=f"{cancer_negative_probability:.2f}",
                             input_data={
                                 'Mutation Count': mutation_count,
                                 'Fraction Genome Altered': fraction_genome,
                                 'Diagnosis Age': diagnosis_age,
                                 'MSI MANTIS Score': msi_mantis,
                                 'MSIsensor Score': msisensor,
                                 'Race Category': race,
                                 'Subtype': subtype,
                                 'Tumor Type': tumor_type
                             })

    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)