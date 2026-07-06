# Car Price Predictor API

A FastAPI web service that predicts the price of a car from six of its specifications, using a polynomial linear regression model trained on the Car Price dataset.

## Overview

The model is trained with the following pipeline:

`StandardScaler` → `PolynomialFeatures` → `LinearRegression`

It takes six numeric features as input and returns a predicted price.

## Features used by the model

| Feature      | Description                         | Example |
|--------------|-------------------------------------|---------|
| `wheelbase`  | Distance between front & rear axles | 88.6    |
| `carlength`  | Length of the car                   | 168.8   |
| `carwidth`   | Width of the car                    | 64.1    |
| `curbweight` | Weight of the car without occupants | 2548    |
| `boreratio`  | Engine bore ratio                   | 3.47    |
| `horsepower` | Engine horsepower                   | 111     |

## Project structure

```
car_price_predictor/
├── train.py                    # Trains the model and saves model.joblib
├── main.py                     # FastAPI app that serves predictions
├── CarPrice_Assignment.csv     # Dataset (you provide this)
├── model.joblib                # Saved model (created by train.py)
├── requirements.txt            # Python dependencies
└── README.md
```

## Requirements

- Python 3.10 or newer
- pip

## Setup

1. **Clone or download** the project, then open a terminal in the project folder.

2. **Create and activate a virtual environment:**

   ```bash
   python3 -m venv venv
   source venv/bin/activate        # On Windows: venv\Scripts\activate
   ```

3. **Install the dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Add the dataset.** Make sure `CarPrice_Assignment.csv` is in the project folder.

## Usage

### Step 1 — Train the model

Run this once to create `model.joblib`:

```bash
python train.py
```

You should see:

```
Saved model.joblib
```

### Step 2 — Start the API

```bash
uvicorn main:app --reload
```

The server runs at `http://127.0.0.1:8000`.

> **Note:** The command is `uvicorn main:app`, where `main` is the filename (`main.py`) and `app` is the FastAPI object inside it.

### Step 3 — Test it

Open the interactive documentation in your browser:

```
http://127.0.0.1:8000/docs
```

From there you can send test requests directly from the browser.

## API reference

### `POST /predict`

Predicts the price of a car.

**Request body:**

```json
{
  "wheelbase": 88.6,
  "carlength": 168.8,
  "carwidth": 64.1,
  "curbweight": 2548,
  "boreratio": 3.47,
  "horsepower": 111
}
```

**Response:**

```json
{
  "predicted_price": 13495.0
}
```

**Example with curl:**

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"wheelbase": 88.6, "carlength": 168.8, "carwidth": 64.1, "curbweight": 2548, "boreratio": 3.47, "horsepower": 111}'
```

## Troubleshooting

| Problem | Cause | Fix |
|---------|-------|-----|
| `Error loading ASGI app. Could not import module "app"` | Wrong filename in command | Use `uvicorn main:app`, not `app:app` |
| `Attribute "app" not found in module "main"` | `main.py` is empty or missing the `app` object | Check the file has content with `cat main.py` |
| `[Errno 98] Address already in use` | Port 8000 already taken by another server | Run `pkill -f uvicorn`, then start again |
| `FileNotFoundError: model.joblib` | Model not trained yet | Run `python train.py` first |
| `FileNotFoundError: CarPrice_Assignment.csv` | Dataset missing | Place the CSV in the project folder |

## Dependencies

- fastapi
- uvicorn
- scikit-learn
- pandas
- joblib

## License

This project is for educational purposes.