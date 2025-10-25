
# Predicción de Ventas - Tailwind + Flask
Reemplaza Streamlit por una interfaz web moderna con Tailwind.

## Cómo ejecutar
```bash
python -m venv .venv
. .venv/Scripts/activate   # Windows
# source .venv/bin/activate  # Linux/Mac

pip install -r requirements.txt
python app.py
```
Abre http://localhost:8000

## Reemplazar algoritmo por tu modelo
En `app.py`, sustituye `forecast_naive(...)` por la carga de tu `.pkl` y la generación de features.
