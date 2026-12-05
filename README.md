# Used Car Price Prediction

**ES 603 Final Project · Fall 2025**

How much might a used car cost given its model, age, mileage, and other specifications? This project trains a neural network on 5,512 used-car records with prices listed in Indian rupees. It estimates prices in U.S. dollars and uses past prediction errors to show a plausible price range alongside each estimate.

The [project notebook](final-project.ipynb) walks through data preparation, model training, and evaluation. Its saved outputs include the training curves, a comparison of predicted and actual prices, and plots of prediction errors.

## How it works

1. **Prepare the data.** The notebook converts prices to U.S. dollars at a fixed rate of ₹83 per US$1, distance to miles, and engine displacement to liters. The model uses the car name, manufacture year, mileage, engine size, seat count, fuel type, transmission, and ownership history.
2. **Train the model.** A scikit-learn preprocessor standardizes numeric inputs and one-hot encodes categorical inputs. The notebook compares 32 Keras configurations. The final model uses two hidden layers with 256 units each and predicts log-transformed prices, which are converted back to dollars for evaluation.
3. **Estimate a price range.** The notebook uses percentiles of the dollar prediction errors to calculate 80% and 90% ranges. It exports the trained model, fitted preprocessor, and range offsets for the original project's Flask form.

## Results

The final training run recorded these results on the 20% evaluation split.

| Metric | Recorded result |
| --- | ---: |
| Mean absolute error (MAE) | $2,690.80 |
| Root mean squared error (RMSE) | $7,743.15 |
| R² | 0.8974 |

The average absolute difference between a prediction and the listed price was about $2,691. RMSE gives larger errors more weight, and its higher value shows that some predictions missed by considerably more. The same split was used to choose the model configuration, report performance, and calculate the ranges, so these figures describe that split and may be optimistic for new data. The dollar values reflect the original market and the notebook's fixed currency conversion.

## Run the notebook

The rendered notebook on GitHub includes the saved results. To train the model yourself, use Python 3.13 and place your copy of the original dataset at `data/car_price.csv` inside the project directory.

```bash
git clone https://github.com/rjmichaelii/es-603-final-project.git
cd es-603-final-project
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab pandas numpy matplotlib scikit-learn tensorflow joblib
python -m jupyterlab
```

Open `final-project.ipynb`, select the virtual environment's Python kernel, and run the cells from top to bottom. The grid search trains 32 models, so it will take longer than the rest of the notebook. The last cell writes `artifacts/model.keras`, `artifacts/preprocess.joblib`, and `artifacts/meta.joblib`. The CSV and Flask app are available in the original course project. This GitHub repository contains the notebook and its saved results.
