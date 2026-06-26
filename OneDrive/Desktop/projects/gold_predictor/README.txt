============================================================
  🥇 GOLD PRICE PREDICTOR — Setup Instructions for Beginners
============================================================

WHAT THIS PROJECT DOES:
  → Downloads 50 years of real gold price data from the internet
  → Trains a machine learning model on that data
  → Predicts gold prices for the next 5 years
  → Shows beautiful charts and saves results to CSV
  → Works EVERY TIME you run it (always gets fresh data!)

------------------------------------------------------------
  STEP 1: INSTALL PYTHON (if you don't have it)
------------------------------------------------------------
  Download Python from: https://www.python.org/downloads/
  ✅ Make sure to CHECK the box "Add Python to PATH" during install!

------------------------------------------------------------
  STEP 2: INSTALL REQUIRED LIBRARIES
------------------------------------------------------------
  Open Command Prompt (Windows) or Terminal (Mac/Linux)
  Navigate to this project folder, then type:

    pip install -r requirements.txt

  This installs everything automatically. Wait for it to finish.

------------------------------------------------------------
  STEP 3: RUN THE PROJECT
------------------------------------------------------------
  In the same Command Prompt / Terminal, type:

    python gold_predict.py

  That's it! The program will:
  ✅ Download fresh gold data from the internet
  ✅ Train the model
  ✅ Show charts on screen
  ✅ Save charts as PNG image
  ✅ Save predictions as CSV (open in Excel!)

------------------------------------------------------------
  STEP 4: VIEW YOUR RESULTS
------------------------------------------------------------
  After running, check the 'gold_results' folder:
    📊 gold_prediction.png  → The chart image
    📋 gold_predictions.csv → Predictions in spreadsheet format

------------------------------------------------------------
  ❓ TROUBLESHOOTING
------------------------------------------------------------
  Error: "No module named yfinance"
  → Run: pip install -r requirements.txt

  Error: "No data downloaded"
  → Check your internet connection and try again

  Charts not showing?
  → They are saved in gold_results/gold_prediction.png
    Open that file manually to view them

------------------------------------------------------------
  🔄 HOW TO RUN AGAIN (to get updated predictions)
------------------------------------------------------------
  Just run the same command again anytime:
    python gold_predict.py

  It ALWAYS downloads the latest data automatically!
  Perfect for checking updated predictions every month or year.

============================================================
