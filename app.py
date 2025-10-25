
from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import os
import joblib
from functools import lru_cache

CSV_PATH = os.environ.get("CSV_PATH", "salesdaily.csv")
DATE_COL = "datum"
CATEGORIES = ["M01AB","M01AE","N02BA","N02BE","N05B","N05C","R03","R06"]
MODELS = {cat: f"modelo_{cat}.pkl" for cat in CATEGORIES}

app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'dev-secret-key')

from flask import session, redirect, url_for
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
from pathlib import Path


DB_PATH = os.environ.get("AUTH_DB_PATH", "auth.db")

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    Path(DB_PATH).touch(exist_ok=True)
    with get_db() as conn:
        conn.execute(
            'CREATE TABLE IF NOT EXISTS users ('
            'id INTEGER PRIMARY KEY AUTOINCREMENT,'
            'email TEXT UNIQUE NOT NULL,'
            'password_hash TEXT NOT NULL,'
            'name TEXT)'
        )
        # 🔽 Nueva tabla de inventario (stock por categoría y usuario)
        conn.execute(
            'CREATE TABLE IF NOT EXISTS inventory ('
            'id INTEGER PRIMARY KEY AUTOINCREMENT,'
            'user_id INTEGER NOT NULL,'
            'category TEXT NOT NULL,'
            'stock INTEGER NOT NULL DEFAULT 0,'
            'updated_at TEXT DEFAULT CURRENT_TIMESTAMP,'
            'UNIQUE(user_id, category))'
        )
        conn.commit()


def get_inventory_map(user_id: int) -> dict:
    with get_db() as conn:
        rows = conn.execute("SELECT category, stock FROM inventory WHERE user_id = ?", (user_id,)).fetchall()
        return {r["category"]: int(r["stock"]) for r in rows}

def upsert_inventory(user_id: int, items: list[tuple[str, int]]):
    with get_db() as conn:
        for cat, stock in items:
            conn.execute(
                "INSERT INTO inventory (user_id, category, stock) VALUES (?, ?, ?) "
                "ON CONFLICT(user_id, category) DO UPDATE SET stock=excluded.stock, updated_at=CURRENT_TIMESTAMP",
                (user_id, cat, int(stock))
            )
        conn.commit()


def current_user():
    uid = session.get('user_id')
    if not uid:
        return None
    with get_db() as conn:
        row = conn.execute('SELECT id, email, name FROM users WHERE id = ?', (uid,)).fetchone()
        return dict(row) if row else None

def login_required(fn):
    from functools import wraps
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not current_user():
            return redirect(url_for('login'))
        return fn(*args, **kwargs)
    return wrapper


# Data load
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"No se encontró el CSV en: {CSV_PATH}. Colócalo junto a app.py o define CSV_PATH.")
df_wide = pd.read_csv(CSV_PATH, sep=";")
df_wide[DATE_COL] = pd.to_datetime(df_wide[DATE_COL], dayfirst=True, errors="coerce")
df_wide = df_wide.sort_values(DATE_COL).dropna(subset=[DATE_COL]).reset_index(drop=True)

def add_features(dates: pd.Series) -> pd.DataFrame:
    X = pd.DataFrame({"datum": dates})
    X["dayofyear"] = X["datum"].dt.dayofyear
    X["weekday"] = X["datum"].dt.weekday
    X["is_weekend"] = (X["weekday"] >= 5).astype(int)
    X["Year"] = X["datum"].dt.year.astype("int16")
    X["Month"] = X["datum"].dt.month.astype("int8")
    return X[["dayofyear","weekday","is_weekend","Year","Month"]]

@lru_cache(maxsize=16)
def load_model(cat: str):
    path = MODELS.get(cat)
    if not path or not os.path.exists(path):
        return None
    return joblib.load(path)

from functools import lru_cache as _lru
@_lru(maxsize=64)
def cached_week_profile(cat: str):
    if cat not in CATEGORIES: 
        return None, None, None
    s = df_wide[[DATE_COL, cat]].dropna().copy()
    if s.empty:
        return None, None, None
    s = s.sort_values(DATE_COL).set_index(DATE_COL)
    full_idx = pd.date_range(s.index.min(), s.index.max(), freq="D")
    s = s.reindex(full_idx)
    s[cat] = s[cat].fillna(0)
    profile = s.groupby(s.index.dayofweek)[cat].mean()
    level = s[cat].tail(28).mean() if len(s) >= 28 else s[cat].mean()
    last = s.index.max()
    return profile, level, last

def forecast_naive(cat: str, horizon_days: int, start_date: str | None):
    profile, level, last = cached_week_profile(cat)
    if profile is None:
        return pd.DataFrame(columns=["date","prediction"])
    if start_date:
        start_dt = pd.to_datetime(start_date, errors="coerce")
        if pd.isna(start_dt) or start_dt <= last:
            start_dt = last + pd.Timedelta(days=1)
    else:
        start_dt = last + pd.Timedelta(days=1)
    idx = pd.date_range(start_dt, periods=horizon_days, freq="D")
    seasonality = profile / max(profile.mean(), 1e-6)
    base = level if not np.isnan(level) and level>0 else profile.mean()
    preds = [float(base * seasonality.get(d.weekday(), 1.0)) for d in idx]
    return pd.DataFrame({"date": idx, "prediction": preds})

@app.route("/")
@login_required
def index():
    return render_template("index.html", user=current_user())

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'GET':
        if current_user():
            return redirect(url_for('inventory_page'))
        return render_template('login.html')
    data = request.form
    email = (data.get('email') or '').strip().lower()
    password = (data.get('password') or '')
    if not email or not password:
        return render_template('login.html', error='Completa todos los campos.'), 400
    with get_db() as conn:
        row = conn.execute('SELECT id, password_hash FROM users WHERE email = ?', (email,)).fetchone()
        if not row or not check_password_hash(row['password_hash'], password):
            return render_template('login.html', error='Credenciales inválidas.'), 401
        session['user_id'] = row['id']
    return redirect(url_for('inventory_page'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'GET':
        if current_user():
            return redirect(url_for('index'))
        return render_template('register.html')
    data = request.form
    name = (data.get('name') or '').strip()
    email = (data.get('email') or '').strip().lower()
    password = (data.get('password') or '')
    confirm = (data.get('confirm') or '')
    if not name or not email or not password or not confirm:
        return render_template('register.html', error='Completa todos los campos.'), 400
    if password != confirm:
        return render_template('register.html', error='Las contraseñas no coinciden.'), 400
    pwd_hash = generate_password_hash(password)
    try:
        with get_db() as conn:
            conn.execute('INSERT INTO users (email, password_hash, name) VALUES (?, ?, ?)', (email, pwd_hash, name))
            conn.commit()
    except sqlite3.IntegrityError:
        return render_template('register.html', error='El correo ya está registrado.'), 400
    return redirect(url_for('login'))

@app.route('/logout', methods=['POST'])
def logout():
    session.clear()
    return redirect(url_for('login'))


@app.route("/api/categories")
@login_required
def api_categories():
    return jsonify(CATEGORIES)

@app.route("/api/predict", methods=["POST"])
@login_required
def api_predict():
    data = request.get_json(force=True)
    categories = data.get("categories")
    cat = data.get("category")
    horizon = int(data.get("horizon", 14))
    horizon = max(1, min(horizon, 90))
    start_date = data.get("start_date")

    # Inventario del usuario actual
    inv = get_inventory_map(current_user()["id"])

    def predict_one(c):
        if c not in CATEGORIES:
            return c, pd.DataFrame(columns=["date","prediction"])
        last_date = df_wide[DATE_COL].max()
        if start_date:
            start_dt = pd.to_datetime(start_date, errors="coerce")
            if pd.isna(start_dt) or start_dt <= last_date:
                start_dt = last_date + pd.Timedelta(days=1)
        else:
            start_dt = last_date + pd.Timedelta(days=1)
        future_idx = pd.date_range(start_dt, periods=horizon, freq="D")
        model = load_model(c)
        if model is not None:
            Xf = add_features(future_idx)
            try:
                yhat = model.predict(Xf)
                out = pd.DataFrame({"date": future_idx, "prediction": yhat})
            except Exception:
                out = forecast_naive(c, horizon, start_date)
        else:
            out = forecast_naive(c, horizon, start_date)

        # Orden + enteros
        out = out.sort_values("date").reset_index(drop=True)
        out["prediction"] = out["prediction"].astype(float).round().astype(int)
        return c, out

    # --- Modo multi ---
    if isinstance(categories, list) and len(categories) > 0:
        results = []
        for c in categories:
            name, df = predict_one(str(c))
            required = int(np.ceil(df["prediction"].sum()))
            stock = int(inv.get(name, 0))
            shortage = max(required - stock, 0)
            surplus  = max(stock - required, 0)
            results.append({
                "category": name,
                "rows": df.to_dict(orient="records"),
                "required": required,
                "stock": stock,
                "shortage": shortage,
                "surplus": surplus
            })
        return jsonify({"mode": "multi", "results": results})

    # --- Modo single ---
    if cat not in CATEGORIES:
        return jsonify({"error": "Categoría inválida"}), 400

    name, out = predict_one(cat)
    required = int(np.ceil(out["prediction"].sum()))
    stock = int(inv.get(name, 0))
    shortage = max(required - stock, 0)
    surplus  = max(stock - required, 0)

    return jsonify({
        "mode": "single",
        "category": name,
        "rows": out.to_dict(orient="records"),
        "required": required,
        "stock": stock,
        "shortage": shortage,
        "surplus": surplus
    })

from flask import send_file  # (si luego descargas plantilla CSV)

@app.route("/inventory", methods=["GET"])
@login_required
def inventory_page():
    inv = get_inventory_map(current_user()["id"])
    return render_template("inventory.html", user=current_user(), inventory=inv, categories=CATEGORIES)

@app.route("/inventory/upload", methods=["POST"])
@login_required
def inventory_upload():
    # Soporta CSV (category,stock) o formulario con pares
    file = request.files.get("file")
    items = []
    if file and file.filename:
        # Parseo simple de CSV: category,stock (con encabezado)
        content = file.read().decode("utf-8").strip().splitlines()
        for line in content[1:]:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                cat = parts[0].upper()
                if cat in CATEGORIES:
                    try:
                        stk = int(float(parts[1]))
                        items.append((cat, max(stk, 0)))
                    except:
                        pass
    else:
        # Alternativa por formulario (category[]=.., stock[]=..)
        cats = request.form.getlist("category[]")
        stocks = request.form.getlist("stock[]")
        for c, s in zip(cats, stocks):
            if c in CATEGORIES:
                try:
                    items.append((c, max(int(float(s)), 0)))
                except:
                    pass

    if not items:
        return jsonify({"ok": False, "msg": "No se detectaron filas válidas."}), 400

    upsert_inventory(current_user()["id"], items)
    return jsonify({"ok": True})

@app.route("/api/inventory", methods=["GET"])
@login_required
def api_inventory():
    return jsonify(get_inventory_map(current_user()["id"]))


if __name__ == "__main__":
    init_db()
    app.run(host="0.0.0.0", port=8000, debug=False, use_reloader=False)

