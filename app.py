# Importing essential libraries and modules

from flask import Flask, render_template, request
from PIL import Image

from model_testing_code import dis_predictor

# ===============================================================================================
# ------------------------------------ FLASK APP -------------------------------------------------

app = Flask(__name__)


@app.route('/')
def home():
    title = 'Pneumonia Detection and Classification'
    return render_template('index.html', title=title)


@app.route('/disease-predict', methods=['GET', 'POST'])
def disease_prediction():
    title = 'Pneumonia Classification'

    if request.method == 'POST':
        file = request.files.get('file')

        if not file:
            return render_template('disease.html', title=title)

        img = Image.open(file)
        img.save('temp_img.png')

        prediction = dis_predictor("temp_img.png")
        print("Prediction:", prediction)

        if prediction == "Bacterial_Pnemonia":
            precaution = "Condition is Bacterial Pneumonia — please consult a doctor for proper treatment."
        elif prediction == "Normal":
            precaution = "Great! No Pneumonia detected."
        else:
            precaution = "Viral Pneumonia detected — please consult a doctor for proper treatment."

        return render_template('disease-result.html', prediction=prediction, precaution=precaution, title=title)

    return render_template('disease.html', title=title)


# ===============================================================================================
if __name__ == '__main__':
    app.run(debug=True)
