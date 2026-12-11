
import os
import io
import base64
import pickle
import datetime as dt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from typing import Optional
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from passlib.context import CryptContext
from pymongo import MongoClient, DESCENDING
from bson import ObjectId
from starlette.middleware.sessions import SessionMiddleware

# -----------------------------
# Config
# -----------------------------
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("MONGO_DB_NAME", "plant_health_db_full")
SECRET_KEY = os.getenv("SECRET_KEY", "change-me-in-production")

client = MongoClient(MONGO_URI)
db = client[DB_NAME]

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

app = FastAPI(title="Plant Health Analytics & ML")

app.add_middleware(SessionMiddleware, secret_key=SECRET_KEY)

app.mount("/static", StaticFiles(directory="../static"), name="static")

templates = Jinja2Templates(directory="../templates")


# -----------------------------
# Helper functions
# -----------------------------
def get_current_user(request: Request):
    user_id = request.session.get("user_id")
    if not user_id:
        return None
    user = db.users.find_one({"_id": ObjectId(user_id)})
    return user


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)


def load_latest_model():
    model_doc = db.models.find_one(sort=[("created_at", DESCENDING)])
    if not model_doc:
        return None, None
    model_bytes = model_doc["model_blob"]
    model = pickle.loads(model_bytes)
    return model, model_doc


# -----------------------------
# Auth routes
# -----------------------------
@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    user = get_current_user(request)
    if user:
        return RedirectResponse("/dashboard")
    return templates.TemplateResponse("login.html", {"request": request, "error": None})


@app.get("/signup", response_class=HTMLResponse)
async def signup_page(request: Request):
    return templates.TemplateResponse("signup.html", {"request": request, "error": None})


@app.post("/signup")
async def signup(
    request: Request,
    name: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
):
    existing = db.users.find_one({"email": email})
    if existing:
        return templates.TemplateResponse(
            "signup.html",
            {"request": request, "error": "Email already registered."},
        )

    user_doc = {
        "name": name,
        "email": email,
        "password_hash": hash_password(password),
        "created_at": dt.datetime.utcnow(),
    }
    result = db.users.insert_one(user_doc)
    request.session["user_id"] = str(result.inserted_id)
    return RedirectResponse("/dashboard", status_code=302)


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request, "error": None})


@app.post("/login")
async def login(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
):
    user = db.users.find_one({"email": email})
    if not user or not verify_password(password, user["password_hash"]):
        return templates.TemplateResponse(
            "login.html",
            {"request": request, "error": "Invalid email or password."},
        )
    request.session["user_id"] = str(user["_id"])
    return RedirectResponse("/dashboard", status_code=302)


@app.get("/logout")
async def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/login", status_code=302)


# -----------------------------
# Profile
# -----------------------------
@app.get("/profile", response_class=HTMLResponse)
async def profile(request: Request):
    user = get_current_user(request)
    if not user:
        return RedirectResponse("/login")
    return templates.TemplateResponse("profile.html", {"request": request, "user": user})


@app.post("/delete-account")
async def delete_account(request: Request):
    user = get_current_user(request)
    if not user:
        return RedirectResponse("/login")

    user_id = user["_id"]

    # Delete user and related predictions
    db.predictions.delete_many({"user_id": user_id})
    db.users.delete_one({"_id": user_id})
    request.session.clear()
    return RedirectResponse("/signup", status_code=302)


# -----------------------------
# Dashboard (Analytics)
# -----------------------------
NUMERIC_COLS = [
    "Soil_Moisture",
    "Ambient_Temperature",
    "Soil_Temperature",
    "Humidity",
    "Light_Intensity",
    "Soil_pH",
    "Nitrogen_Level",
    "Phosphorus_Level",
    "Potassium_Level",
    "Chlorophyll_Content",
    "Electrochemical_Signal",
]

@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request):
    user = get_current_user(request)
    if not user:
        return RedirectResponse("/login")

    dataset_docs = list(db.dataset.find())
    if not dataset_docs:
        return templates.TemplateResponse(
            "dashboard.html",
            {
                "request": request,
                "user": user,
                "stats": None,
                "condition_plot": None,
                "moisture_hist": None,
                "message": "No dataset found. Please run the training script to load data.",
            },
        )

    df = pd.DataFrame(dataset_docs)

    # Basic stats using pandas
    stats = df[NUMERIC_COLS].describe().to_html(classes="table table-striped table-sm")

    # Plant health status frequency
    condition_counts = df["Plant_Health_Status"].value_counts()

    fig1, ax1 = plt.subplots()
    condition_counts.plot(kind="bar", ax=ax1)
    ax1.set_title("Plant Health Status Frequency")
    ax1.set_xlabel("Health Status")
    ax1.set_ylabel("Count")
    fig1.tight_layout()
    buf1 = io.BytesIO()
    fig1.savefig(buf1, format="png")
    plt.close(fig1)
    condition_plot_b64 = base64.b64encode(buf1.getvalue()).decode("utf-8")

    # Soil moisture distribution
    fig2, ax2 = plt.subplots()
    df["Soil_Moisture"].hist(ax=ax2, bins=10)
    ax2.set_title("Soil Moisture Distribution")
    ax2.set_xlabel("Soil_Moisture")
    ax2.set_ylabel("Frequency")
    fig2.tight_layout()
    buf2 = io.BytesIO()
    fig2.savefig(buf2, format="png")
    plt.close(fig2)
    moisture_hist_b64 = base64.b64encode(buf2.getvalue()).decode("utf-8")

    return templates.TemplateResponse(
        "dashboard.html",
        {
            "request": request,
            "user": user,
            "stats": stats,
            "condition_plot": condition_plot_b64,
            "moisture_hist": moisture_hist_b64,
            "message": None,
        },
    )


# -----------------------------
# ML Prediction
# -----------------------------
@app.get("/predict", response_class=HTMLResponse)
async def predict_page(request: Request):
    user = get_current_user(request)
    if not user:
        return RedirectResponse("/login")
    return templates.TemplateResponse("predict.html", {"request": request, "user": user, "error": None})


@app.post("/predict")
async def make_prediction(
    request: Request,
    Soil_Moisture: float = Form(...),
    Ambient_Temperature: float = Form(...),
    Soil_Temperature: float = Form(...),
    Humidity: float = Form(...),
    Light_Intensity: float = Form(...),
    Soil_pH: float = Form(...),
    Nitrogen_Level: float = Form(...),
    Phosphorus_Level: float = Form(...),
    Potassium_Level: float = Form(...),
    Chlorophyll_Content: float = Form(...),
    Electrochemical_Signal: float = Form(...),
):
    user = get_current_user(request)
    if not user:
        return RedirectResponse("/login")

    model, model_doc = load_latest_model()
    if model is None:
        return templates.TemplateResponse(
            "predict.html",
            {"request": request, "user": user, "error": "No model found. Run training script first."},
        )

    X = [[
        Soil_Moisture,
        Ambient_Temperature,
        Soil_Temperature,
        Humidity,
        Light_Intensity,
        Soil_pH,
        Nitrogen_Level,
        Phosphorus_Level,
        Potassium_Level,
        Chlorophyll_Content,
        Electrochemical_Signal,
    ]]
    prediction = model.predict(X)[0]

    prediction_doc = {
        "user_id": user["_id"],
        "input": {
            "Soil_Moisture": Soil_Moisture,
            "Ambient_Temperature": Ambient_Temperature,
            "Soil_Temperature": Soil_Temperature,
            "Humidity": Humidity,
            "Light_Intensity": Light_Intensity,
            "Soil_pH": Soil_pH,
            "Nitrogen_Level": Nitrogen_Level,
            "Phosphorus_Level": Phosphorus_Level,
            "Potassium_Level": Potassium_Level,
            "Chlorophyll_Content": Chlorophyll_Content,
            "Electrochemical_Signal": Electrochemical_Signal,
        },
        "prediction": prediction,
        "model_id": model_doc["_id"],
        "created_at": dt.datetime.utcnow(),
    }
    db.predictions.insert_one(prediction_doc)

    # Good/bad separation: Healthy vs others
    template_name = "result_good.html" if str(prediction).lower() == "healthy" else "result_bad.html"

    return templates.TemplateResponse(
        template_name,
        {
            "request": request,
            "user": user,
            "prediction": prediction,
            "input": prediction_doc["input"],
        },
    )


@app.get("/health")
async def health_check():
    return {"status": "ok"}
