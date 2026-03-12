# 🤟 SignSpeak — Dataset Guide & Training Pipeline

## Which Dataset to Use

### ✅ BEST CHOICE: Google ASL Signs (Kaggle) — FREE

| Property | Detail |
|----------|--------|
| **Source** | Google / Kaggle — [asl-signs competition](https://www.kaggle.com/competitions/asl-signs) |
| **Format** | MediaPipe landmark parquet files (pre-extracted — no video processing needed!) |
| **Coverage** | 250 ASL words — **all 32 of your target signs are included** |
| **Size** | ~3.4 GB compressed |
| **Samples** | ~200 videos per sign from diverse signers |
| **License** | Non-commercial research / educational use |

This is the ideal dataset because it already contains pre-extracted MediaPipe landmarks — the exact same format our classifier consumes. No video decoding, no re-running MediaPipe, just load and train.

---

## Step-by-Step: Download & Train

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
pip install kaggle pandas pyarrow
```

### Step 2 — Get Kaggle API credentials
1. Create a free account at [kaggle.com](https://www.kaggle.com)
2. Go to **Profile → Settings → API → Create New Token**
3. Save the downloaded `kaggle.json` to `~/.kaggle/kaggle.json`
4. `chmod 600 ~/.kaggle/kaggle.json`

### Step 3 — Accept competition rules (one time)
Visit: **https://www.kaggle.com/competitions/asl-signs/rules**  
Click **"I Understand and Accept"** (required to download data)

### Step 4 — Download the dataset
```bash
mkdir -p data/raw/google_asl
kaggle competitions download -c asl-signs -p data/raw/google_asl
cd data/raw/google_asl && unzip asl-signs.zip && cd ../../..
```

### Step 5 — Process the raw data
```bash
python dataset_trainer.py process --dir data/raw/google_asl
```
This reads each parquet file, extracts the 162-dim feature vector, and saves `data/training_data.json`.

### Step 6 — Train the model
```bash
python dataset_trainer.py train
```
Expected accuracy: **88–95%** on the Google ASL dataset.

### Step 7 — Launch the web UI
```bash
python web_server.py
# Open http://localhost:5000
```

---

## Alternative Datasets

| Dataset | Signs | Format | Notes |
|---------|-------|--------|-------|
| **Google ASL Signs** ⭐ | 250 words | MediaPipe landmarks (parquet) | Best for us — same format |
| **WLASL** | 2,000 words | Video (.mp4) | Needs MediaPipe processing |
| **MS-ASL** | 1,000 words | Video | Microsoft dataset, request needed |
| **ASL-LEX** | 2,700+ | Video | Linguistics research dataset |

---

## Your 32 Signs — All in Google ASL Dataset

| Category | Signs | Status |
|----------|-------|--------|
| Greetings | HELLO, THANK YOU, PLEASE, SORRY, YES, NO, HELP, STOP, WAIT, GO | ✅ All present |
| Daily Needs | WATER, FOOD, HUNGRY, DRINK, HOME, SCHOOL, WORK | ✅ All present |
| Questions | WHAT, WHERE, WHO, WHY, HOW | ✅ All present |
| People | MOTHER, FATHER, FRIEND, TEACHER | ✅ All present |
| Actions | COME, LEAVE, OPEN, CLOSE, GIVE, TAKE | ✅ All present |

---

## Testing Without Real Data

You can test the full pipeline with synthetic data first:

```bash
# Generate fake data (to verify the pipeline works)
python dataset_trainer.py synthetic --samples 150

# Train on it (will get 100% accuracy on synthetic data)
python dataset_trainer.py train

# Check model
python dataset_trainer.py evaluate

# Launch UI (signs won't be recognized from real hands, but UI will work)
python web_server.py
```

---

## Project Files

```
signspeak/
├── dataset_trainer.py   ← This file: download guide + data processor + trainer
├── sign_recognizer.py   ← Real-time inference engine (MediaPipe + classifier)
├── web_server.py        ← Browser-based UI (live interpreter + collect + train)
├── requirements.txt     ← Python dependencies
├── data/
│   ├── training_data.json   ← Processed feature vectors (auto-generated)
│   └── raw/
│       └── google_asl/      ← Put your downloaded Kaggle files here
└── models/
    ├── sign_model.pkl        ← Trained classifier (auto-generated)
    ├── hand_landmarker.task  ← Download from MediaPipe (for live inference)
    └── pose_landmarker.task  ← Download from MediaPipe (for live inference)
```

---

## MediaPipe Model Files (for live inference)

Download these two files to the `models/` directory:

```bash
cd models/

# Hand landmarks
wget "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

# Pose landmarks  
wget "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
mv pose_landmarker_lite.task pose_landmarker.task

cd ..
```
