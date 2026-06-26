
import warnings
warnings.filterwarnings('ignore')   

import yfinance as yf              
import pandas as pd                 
import numpy as np                 
import matplotlib.pyplot as plt     
import matplotlib.dates as mdates
from sklearn.linear_model import LinearRegression   # Our prediction model
from sklearn.preprocessing import PolynomialFeatures
from datetime import datetime, timedelta
import os

YEARS_OF_HISTORY = 50       # How many years of past data to fetch
YEARS_TO_PREDICT = 5        # How many years into future to predict
GOLD_TICKER      = "GC=F"   # This is gold's code on Yahoo Finance
OUTPUT_FOLDER    = "gold_results"  # Folder where we save charts

def create_output_folder():
    """Makes a folder called 'gold_results' to save our charts."""
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)
        print(f"✅ Created folder: '{OUTPUT_FOLDER}'")
    else:
        print(f"📁 Folder '{OUTPUT_FOLDER}' already exists. Saving files there.")


def download_gold_data():
    """
    Downloads real gold price data from Yahoo Finance.
    GC=F is the symbol for Gold Futures (the most common gold price).
    """
    print("\n📡 Connecting to internet to download gold prices...")

    # Calculate the date range 
    end_date   = datetime.today()
    start_date = end_date - timedelta(days=YEARS_OF_HISTORY * 365)

    print(f"   📅 Fetching data from {start_date.strftime('%Y-%m-%d')} "
          f"to {end_date.strftime('%Y-%m-%d')}")

    try:
        # Download data using yfinance
        data = yf.download(
            GOLD_TICKER,
            start=start_date.strftime('%Y-%m-%d'),
            end=end_date.strftime('%Y-%m-%d'),
            progress=False,   # Don't show download progress bar
            auto_adjust=True
        )

        if data.empty:
            print("❌ ERROR: No data downloaded. Check your internet connection!")
            return None

        # We only want the 'Close' (closing price) column
        gold = data[['Close']].copy()
        gold.columns = ['Price_USD']       # Rename for clarity
        gold.dropna(inplace=True)          # Remove any empty rows

        print(f"✅ Downloaded {len(gold)} daily price records!")
        print(f"   💰 Earliest price : ${gold['Price_USD'].iloc[0]:.2f}")
        print(f"   💰 Latest price   : ${gold['Price_USD'].iloc[-1]:.2f}")
        print(f"   📈 All-time high   : ${gold['Price_USD'].max():.2f}")
        print(f"   📉 All-time low    : ${gold['Price_USD'].min():.2f}")

        return gold

    except Exception as e:
        print(f"❌ ERROR downloading data: {e}")
        print("   → Make sure you have internet and yfinance installed.")
        return None

def prepare_data(gold):
    """
    Machine learning models understand NUMBERS, not dates.
    So we convert each date into a number (days since start).
    Example: Day 1, Day 2, Day 3... Day 18000
    """
    print("\n🔧 Preparing data for prediction model...")

    # Convert the date index to a number (days since first date)
    gold['Day_Number'] = (gold.index - gold.index[0]).days

    # Also save year as a number for plotting
    gold['Year'] = gold.index.year

    print(f"   First day number : {gold['Day_Number'].iloc[0]}")
    print(f"   Last day number  : {gold['Day_Number'].iloc[-1]}")
    print("✅ Data prepared!")

    return gold

def train_model(gold):
    """
    We use Polynomial Regression — a method that finds a curved
    line that best fits all the historical price points.

    Think of it like drawing the best possible curved line
    through all the price dots on a graph.
    """
    print("\n🤖 Training the prediction model...")

    # X = input (day numbers), y = output (prices)
    X = gold[['Day_Number']].values     # 2D array of day numbers
    y = gold['Price_USD'].values        # Array of prices

    # Polynomial degree 3 = curved line (better than straight line for gold)
    poly = PolynomialFeatures(degree=3)
    X_poly = poly.fit_transform(X)

    # Create and train the model
    model = LinearRegression()
    model.fit(X_poly, y)

    # How accurate is our model on historical data?
    score = model.score(X_poly, y)
    print(f"   📊 Model accuracy (R² score): {score:.4f} "
          f"({score*100:.1f}% of variance explained)")
    print("✅ Model trained!")

    return model, poly


def predict_future(gold, model, poly):
    """
    Uses the trained model to predict prices for the next 5 years.
    We create future day numbers and ask the model: "what price would you predict?"
    """
    print(f"\n🔮 Predicting gold prices for next {YEARS_TO_PREDICT} years...")

    last_day   = gold['Day_Number'].iloc[-1]
    last_date  = gold.index[-1]

    # Create future dates (one per month for smoother graph)
    future_dates    = pd.date_range(
        start=last_date + timedelta(days=1),
        periods=YEARS_TO_PREDICT * 12,
        freq='MS'   # Monthly start
    )

    # Convert future dates to day numbers
    future_day_nums = [(d - gold.index[0]).days for d in future_dates]
    future_day_nums = np.array(future_day_nums).reshape(-1, 1)

    # Apply polynomial transformation & predict
    X_future        = poly.transform(future_day_nums)
    predicted_prices = model.predict(X_future)

    # Build a DataFrame with results
    future_df = pd.DataFrame({
        'Date'        : future_dates,
        'Predicted_Price': predicted_prices
    }).set_index('Date')

    # Show summary
    print(f"   📅 Prediction period: {future_dates[0].strftime('%b %Y')} "
          f"→ {future_dates[-1].strftime('%b %Y')}")
    print(f"   💰 Predicted price (Year 1) : ${predicted_prices[11]:.2f}")
    print(f"   💰 Predicted price (Year 3) : ${predicted_prices[35]:.2f}")
    print(f"   💰 Predicted price (Year 5) : ${predicted_prices[-1]:.2f}")
    print("✅ Predictions ready!")

    return future_df



def draw_charts(gold, future_df):
    """
    Creates two charts:
    1. Historical prices (last 50 years)
    2. Historical + 5-year prediction combined
    """
    print("\n🎨 Drawing charts...")

    chart_file = os.path.join(OUTPUT_FOLDER, "gold_prediction.png")

    # Use a dark, professional style
    plt.style.use('dark_background')

    fig, axes = plt.subplots(2, 1, figsize=(16, 12))
    fig.patch.set_facecolor('#0d0d0d')

    gold_color      = '#FFD700'   # Classic gold yellow
    predict_color   = '#FF6B35'   # Orange for predictions
    fill_color      = '#FF6B3520' # Semi-transparent orange

    # ---- CHART 1: Historical Prices ----
    ax1 = axes[0]
    ax1.set_facecolor('#111111')
    ax1.plot(gold.index, gold['Price_USD'],
             color=gold_color, linewidth=1.2, label='Historical Gold Price')
    ax1.fill_between(gold.index, gold['Price_USD'], alpha=0.15, color=gold_color)
    ax1.set_title(f'📊 Gold Price — Last {YEARS_OF_HISTORY} Years',
                  color='white', fontsize=14, pad=12, fontweight='bold')
    ax1.set_ylabel('Price (USD per oz)', color='#aaaaaa')
    ax1.tick_params(colors='#aaaaaa')
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))
    ax1.legend(facecolor='#222222', labelcolor='white')
    ax1.grid(alpha=0.15, linestyle='--')
    for spine in ax1.spines.values():
        spine.set_edgecolor('#333333')

    # Annotate latest price
    ax1.annotate(
        f"Latest: ${gold['Price_USD'].iloc[-1]:.0f}",
        xy=(gold.index[-1], gold['Price_USD'].iloc[-1]),
        xytext=(-120, -30), textcoords='offset points',
        color=gold_color, fontsize=10,
        arrowprops=dict(arrowstyle='->', color=gold_color, lw=1.5)
    )

    # ---- CHART 2: Historical + Prediction ----
    ax2 = axes[1]
    ax2.set_facecolor('#111111')

    # Show only last 10 years of history for clarity
    recent_start = gold.index[-1] - timedelta(days=10*365)
    recent_gold  = gold[gold.index >= recent_start]

    ax2.plot(recent_gold.index, recent_gold['Price_USD'],
             color=gold_color, linewidth=1.5, label='Historical (last 10yr)')

    ax2.plot(future_df.index, future_df['Predicted_Price'],
             color=predict_color, linewidth=2.5, linestyle='--',
             label=f'{YEARS_TO_PREDICT}-Year Prediction')

    # Confidence band (±15% uncertainty)
    upper = future_df['Predicted_Price'] * 1.15
    lower = future_df['Predicted_Price'] * 0.85
    ax2.fill_between(future_df.index, lower, upper,
                     alpha=0.2, color=predict_color,
                     label='Confidence Band (±15%)')

    # Vertical divider between history and future
    ax2.axvline(x=gold.index[-1], color='#888888', linestyle=':', linewidth=1.5)
    ax2.text(gold.index[-1], ax2.get_ylim()[0] * 1.05,
             ' TODAY', color='#888888', fontsize=9)

    ax2.set_title(f'🔮 Gold Price Prediction — Next {YEARS_TO_PREDICT} Years',
                  color='white', fontsize=14, pad=12, fontweight='bold')
    ax2.set_ylabel('Price (USD per oz)', color='#aaaaaa')
    ax2.tick_params(colors='#aaaaaa')
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))
    ax2.legend(facecolor='#222222', labelcolor='white')
    ax2.grid(alpha=0.15, linestyle='--')
    for spine in ax2.spines.values():
        spine.set_edgecolor('#333333')

    # Main title
    fig.suptitle('🥇 Gold Price Analysis & Prediction',
                 color=gold_color, fontsize=18, fontweight='bold', y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(chart_file, dpi=150, bbox_inches='tight', facecolor='#0d0d0d')
    plt.show()

    print(f"✅ Chart saved to: {chart_file}")



def save_predictions_csv(future_df):
    """Saves the predicted prices to a spreadsheet you can open in Excel."""
    csv_file = os.path.join(OUTPUT_FOLDER, "gold_predictions.csv")
    future_df['Predicted_Price'] = future_df['Predicted_Price'].round(2)
    future_df.to_csv(csv_file)
    print(f"✅ Predictions saved to CSV: {csv_file}")

def print_yearly_summary(future_df):
    """Prints a clean table of predicted prices year by year."""
    print("\n" + "="*50)
    print("  📋 YEARLY PREDICTION SUMMARY")
    print("="*50)
    print(f"  {'Year':<10} {'Predicted Price (USD)'}")
    print("-"*50)

    for year in future_df.index.year.unique():
        year_data = future_df[future_df.index.year == year]
        avg_price = year_data['Predicted_Price'].mean()
        print(f"  {year:<10} ${avg_price:>10,.2f}")

    print("="*50)


def main():
    print("=" * 60)
    print("  🥇 GOLD PRICE PREDICTOR — Starting...")
    print("=" * 60)

    # Run all steps in order
    create_output_folder()           # Step 3
    gold = download_gold_data()      # Step 4

    if gold is None:
        print("\n❌ Could not fetch data. Please check your internet and try again.")
        return

    gold       = prepare_data(gold)               
    model, poly = train_model(gold)                
    future_df  = predict_future(gold, model, poly) 
    draw_charts(gold, future_df)                   
    save_predictions_csv(future_df)                
    print_yearly_summary(future_df)                

    print("\n🎉 All done! Check the 'gold_results' folder for your files.")
    print("   Run this script anytime to get fresh, updated predictions!")


if __name__ == "__main__":
    main()
