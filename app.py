from flask import Flask, request, render_template
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

app = Flask(__name__)

# Load model
model = load_model("crop_disease_model.h5")

# Class names
class_names = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato__Tomato_mosaic_virus",
    "Tomato_healthy"
]

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':

        file = request.files['file']
        if file.filename == '':
            return "No file selected"

        os.makedirs("static", exist_ok=True)
        filepath = os.path.join("static", file.filename)
        file.save(filepath)

        # Image preprocessing
        img = image.load_img(filepath, target_size=(128, 128))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0

        # Prediction
        prediction = model.predict(img_array)
        index = np.argmax(prediction)

        result = class_names[index]

        # Clean output
        result = result.replace("___", " ")
        result = result.replace("_", " ")
        result = result.title()

        if "Healthy" in result:
            result = "Healthy Plant"
        else:
            result += " disease"

        confidence = round(np.max(prediction) * 100, 2)

        return render_template(
            "index.html",
            prediction=result,
            confidence=confidence,
            image_path=filepath
        )

    return render_template("index.html")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)