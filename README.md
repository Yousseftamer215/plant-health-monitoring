# Plant Health Monitoring

> Full-stack web app that predicts plant health from IoT sensor readings, built with **FastAPI, MongoDB and scikit-learn**.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white) ![MongoDB](https://img.shields.io/badge/MongoDB-47A248?style=flat-square&logo=mongodb&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white) ![Jinja](https://img.shields.io/badge/Jinja-B41717?style=flat-square&logo=jinja&logoColor=white) ![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)

Users sign up, explore sensor statistics on a dashboard, and submit soil and environment readings to get an instant health prediction from a Random Forest model. All users, models and predictions live in MongoDB.

## Features

- **Authentication:** sign up, log in, profile page, delete account with all predictions
- **Dashboard:** pandas statistics over every numeric sensor and Matplotlib charts (health-status frequency, soil-moisture distribution)
- **Machine learning:** `RandomForestClassifier` predicting `Plant_Health_Status`; the trained model is stored in MongoDB and every prediction is logged
- **MongoDB showcase** (`mongo_queries.js`): CRUD, indexes with `explain()`, an aggregation pipeline and a multi-document transaction

## Dataset

`plant_health_data.csv` holds sensor readings with these inputs:

Soil moisture · ambient temperature · soil temperature · humidity · light intensity · soil pH · nitrogen · phosphorus · potassium · chlorophyll content · electrochemical signal

The target is `Plant_Health_Status`.

## Project structure

```
├── backend/main.py           # FastAPI app: routes, auth, prediction
├── ml/train_model.py         # trains the model and loads the dataset into MongoDB
├── templates/                # Jinja2 pages (login, dashboard, predict, profile, ...)
├── static/
├── plant_health_ml.ipynb     # exploratory analysis and model experiments
├── plant_health_data.csv
└── mongo_queries.js          # CRUD, indexes, aggregation, transactions
```

## Quick start

Requires Python 3.10+ and a running MongoDB instance.

```bash
pip install -r requirements.txt

export PLANT_DATA_CSV="$(pwd)/plant_health_data.csv"
export MONGO_URI="mongodb://localhost:27017"
export MONGO_DB_NAME="plant_health_db"
export SECRET_KEY="change-this"

cd ml && python train_model.py && cd ..
uvicorn backend.main:app --reload
```

Then open <http://127.0.0.1:8000>.

## Author

**Youssef Tamer Faisal** — AI & Data Science, AASTMT
[LinkedIn](https://www.linkedin.com/in/youssef-tamer-812b162b5/) · [GitHub](https://github.com/Yousseftamer215)

## License

Released under the [MIT License](LICENSE).
