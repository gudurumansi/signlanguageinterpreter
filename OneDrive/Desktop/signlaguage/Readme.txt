📁 Step 1 — Set Up Your Project Folder

Create a new folder anywhere on your computer, e.g. signspeak
Download all 5 files from above and put them inside that folder
Open VS Code → File → Open Folder → select your signspeak folder

Your folder should look like:
signspeak/
├── dataset_trainer.py
├── sign_recognizer.py
├── web_server.py
├── requirements.txt
└── DATASET_GUIDE.md

🐍 Step 2 — Install Python
If you don't have Python installed:

Go to https://www.python.org/downloads
Download Python 3.10 or 3.11 (not 3.12+ — MediaPipe has issues with it)
During install, check the box "Add Python to PATH"

Verify in VS Code terminal (Terminal → New Terminal):
bashpython --version
# Should show Python 3.10.x or 3.11.x

📦 Step 3 — Install Dependencies
In the VS Code terminal (make sure you're inside the signspeak folder):
bashpip install mediapipe opencv-python numpy scikit-learn pandas pyarrow kaggle
This will take 2–3 minutes. You should see it downloading packages.

🤖 Step 4 — Download MediaPipe Model Files
You need two model files for the live camera to work. Run these in your terminal:
On Windows:
powershellmkdir models
curl -o models/hand_landmarker.task "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
curl -o models/pose_landmarker.task "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
On Mac/Linux:
bashmkdir -p models
wget -O models/hand_landmarker.task "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
wget -O models/pose_landmarker.task "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"

📥 Step 5 — Get the Training Dataset
A) Set up Kaggle:

Create a free account at kaggle.com
Go to Profile (top right) → Settings → API → Create New Token
It downloads a file called kaggle.json
Place it here:

Windows: C:\Users\YourName\.kaggle\kaggle.json
Mac/Linux: ~/.kaggle/kaggle.json



B) Accept the competition rules (required once):

Visit: https://www.kaggle.com/competitions/asl-signs/rules
Click "I Understand and Accept"

C) Download the dataset:
bashmkdir -p data/raw/google_asl
kaggle competitions download -c asl-signs -p data/raw/google_asl
D) Unzip it:
bash# Windows
cd data/raw/google_asl
tar -xf asl-signs.zip
cd ../../..

# Mac/Linux
cd data/raw/google_asl && unzip asl-signs.zip && cd ../../..

🏋️ Step 6 — Process Data & Train
bash# Process the raw dataset into features (takes 5-10 mins)
python dataset_trainer.py process --dir data/raw/google_asl

# Train the model (takes 1-2 mins)
python dataset_trainer.py train

# Check accuracy
python dataset_trainer.py evaluate
You should see 88–95% accuracy reported.

🌐 Step 7 — Launch & Use
bashpython web_server.py
Open your browser and go to: http://localhost:5000
You'll see the SignSpeak UI with 3 tabs — go to Live Interpreter, click Start Camera, and start signing! 🤟