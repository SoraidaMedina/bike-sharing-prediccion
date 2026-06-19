from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Cargar modelo, scaler y columnas una sola vez al iniciar la app
modelo = joblib.load('modelo_bikesharing.pkl')
scaler = joblib.load('scaler_bikesharing.pkl')
columnas = joblib.load('columnas_bikesharing.pkl')


@app.route('/', methods=['GET', 'POST'])
def index():
    prediccion = None
    error = None

    if request.method == 'POST':
        try:
            # Leer los valores del formulario en el mismo orden que 'columnas'
            valores = {col: [float(request.form[col])] for col in columnas}
            X_nuevo = pd.DataFrame(valores, columns=columnas)

            X_escalado = scaler.transform(X_nuevo)
            resultado = modelo.predict(X_escalado)[0]
            prediccion = round(resultado)

        except Exception as e:
            error = f"Error al procesar los datos: {e}"

    return render_template('index.html', prediccion=prediccion, error=error)


if __name__ == '__main__':
    app.run(debug=True)