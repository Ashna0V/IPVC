# 🤟 SignBridge — Sign Language Recognition System

## Folder Structure
```
SignBridge/
├── app.py                 ← Flask backend (run this)
├── train_model.py         ← Optional: train your own CNN model
├── requirements.txt       ← Python packages
├── README.md
├── static/
│   ├── css/
│   │   └── style.css      ← All styles
│   └── js/
│       └── main.js        ← All frontend logic
├── templates/
│   └── index.html         ← Main UI page
├── models/                ← Trained models go here (auto-created)
└── data/                  ← Training data goes here (auto-created)
```

## Setup in VS Code

### Step 1 — Open the project
File → Open Folder → select the `SignBridge` folder

### Step 2 — Open a terminal in VS Code
Terminal → New Terminal  (or press Ctrl + `)

### Step 3 — Create virtual environment
```bash
python -m venv venv
```

### Step 4 — Activate it
Windows:
```bash
venv\Scripts\activate
```
Mac/Linux:
```bash
source venv/bin/activate
```

### Step 5 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 6 — Run the app
```bash
python app.py
```

### Step 7 — Open in browser
Go to:  http://127.0.0.1:5000

---

## Features
- 📷 Live webcam sign detection (A B D E I L V W Y + GOOD)
- 💬 Sentence builder with debounce
- 🔊 Text-to-Speech via browser Web Speech API
- 🌐 Translate to Tamil / Hindi / French / Spanish
- 💬 WhatsApp-style chat interface
- 😊 Emotion detection (face + expression)
- 📚 Learning mode with accuracy scoring
- 🔠 Full ASL alphabet reference guide

---

## Optional: Train your own model
For higher accuracy, run:
```bash
python train_model.py
```
- Option 1: collect data via webcam (press A-Z to label, SPACE to save)
- Option 2: train the MLP model
- Then follow the instructions printed in the console to plug it into `app.py`