# House Price Prediction

A machine learning REST API built with **FastAPI** and **scikit-learn** that predicts California median house prices using a `RandomForestRegressor` trained on the California Housing dataset.

---

## System Architecture

```mermaid
flowchart LR
    subgraph DataAndTraining["Data & Training Pipeline"]
        D["California Housing Dataset (sklearn.datasets)"] --> E["explore.py (Inspect DataFrame)"]
        D --> T["train.py (80/20 Split, RandomForestRegressor)"]
        T --> M["house.joblib (Trained Model via Git LFS)"]
        T --> F["housefeature.joblib (Feature Column Names)"]
    end

    subgraph Serving["FastAPI Inference Service (main.py)"]
        M --> APP["FastAPI App"]
        F --> APP
        C["Client / API Consumer"] -->|"GET /"| APP
        C -->|"GET /health"| APP
        C -->|"POST /predict"| APP
        C -->|"POST /predictfile"| APP
    end
```

---

## Prediction Request Flow

```mermaid
sequenceDiagram
    participant Client
    participant FastAPI as "FastAPI (main.py)"
    participant Pydantic as "Pydantic (input model)"
    participant Model as "RandomForestRegressor (house.joblib)"

    Client->>FastAPI: POST /predict (8 housing features JSON)
    FastAPI->>Pydantic: Validate & parse float fields
    alt Invalid payload
        Pydantic-->>Client: 422 Unprocessable Entity
    else Valid payload
        Pydantic-->>FastAPI: Validated input object
        FastAPI->>Model: predict(1-row DataFrame)
        Model-->>FastAPI: Predicted target (in $100,000s)
        FastAPI-->>Client: Predicted price (target * 100000)
    end
```

---

## Project Structure

| File | Description |
| :--- | :--- |
| `main.py` | FastAPI application exposing `/`, `/health`, and `/predict` endpoints |
| `train.py` | Trains a 100-tree `RandomForestRegressor` (`test_size=0.2`, `random_state=42`) and saves model artifacts |
| `explore.py` | Loads the California Housing dataset into a pandas DataFrame and prints the first 5 rows |
| `house.joblib` | Serialized `RandomForestRegressor` model (tracked with Git LFS) |
| `housefeature.joblib` | Serialized list of the 8 input feature column names |
| `requirements.txt` | Python package dependencies (`fastapi`, `uvicorn`, `scikit-learn`, `pandas`, `joblib`, etc.) |
| `.gitattributes` | Git LFS tracking configuration for `house.joblib` |
| `.gitignore` | Ignores `venv/`, `__pycache__/`, `*.pyc`, `.env`, and `.ipynb_checkpoints/` |

---

## Getting Started

### 1. Clone the Repository

Because `house.joblib` (~138 MiB) is stored using **Git LFS**, ensure Git LFS is installed before cloning or pulling:

```bash
git lfs install
git clone https://github.com/SATYA-916/House-Price-Prediction.git
cd House-Price-Prediction
git lfs pull
```

### 2. Create Virtual Environment & Install Dependencies

```bash
python -m venv venv
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# macOS / Linux
# source venv/bin/activate

pip install -r requirements.txt
```

---

## Usage

### Explore the Dataset

```bash
python explore.py
```

### Retrain the Model (Optional)

Generates fresh `house.joblib` and `housefeature.joblib` artifacts and prints `R2` and `MAE` metrics:

```bash
python train.py
```

### Run the FastAPI Server

```bash
uvicorn main:app --reload
```

Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

---

## API Endpoints

### `GET /`
Returns a basic welcome payload.

### `GET /health`
Returns model metadata, expected feature list, and recorded average error (`32773`).

### `POST /predict`
Accepts the 8 California Housing features as floats and returns the predicted house price in USD:

| Feature | Type | Description |
| :--- | :--- | :--- |
| `MedInc` | `float` | Median income in block group |
| `HouseAge` | `float` | Median house age in block group |
| `AveRooms` | `float` | Average number of rooms per household |
| `AveBedrms` | `float` | Average number of bedrooms per household |
| `Population` | `float` | Block group population |
| `AveOccup` | `float` | Average number of household members |
| `Latitude` | `float` | Block group latitude |
| `Longitude` | `float` | Block group longitude |

#### Example Request

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.9841,
    "AveBedrms": 1.0238,
    "Population": 322.0,
    "AveOccup": 2.5556,
    "Latitude": 37.88,
    "Longitude": -122.23
  }'
```

### `POST /predictfile`
Accepts a multipart CSV file upload (`f`) containing the 8 required feature columns, appends a `prediction` column (`model.predict(...) * 100000`), and streams the resulting CSV back as `predictions.csv` (`text/csv`). Returns HTTP `400` if any required columns are missing or the CSV is invalid.

```bash
curl -X POST "http://127.0.0.1:8000/predictfile" \
  -F "f=@houses.csv" \
  -o predictions.csv
```
