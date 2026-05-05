import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os

# 📂 Model Path
MODEL_PATH = os.path.join("models", "medicinal_plant_model.h5")

# ✅ Load model once
model = None
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model Loaded Successfully")
else:
    print("❌ Model file not found!")


# 🌿 Classes (must match dataset folder names)
classes = [
    'Aloevera','Amla','Ashwagandha','Avacado','Betel',
    'Curry_Leaf','Henna','Hibiscus','Jasmine','Lemon',
    'Mint','Nagadali','Neem','Pappaya','Rose','Sapota','Tulasi'
]


# 🔮 Prediction Function
def predict_medicinal_plant(img_path):

    if model is None:
        return "Error", "Model not loaded", "Check model path", 0.0

    try:
        # 📷 Load image
        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0

        # 🔮 Predict
        prediction = model.predict(img_array)

        index = np.argmax(prediction)
        plant_name = classes[index]

        confidence = round(float(prediction[0][index]) * 100, 2)

        # 🌿 IF-ELIF Medicinal Info
        if plant_name == "Aloevera":
            uses = "Skin treatment, wound healing, burns"
            benefits = "Improves skin health and hydration"

        elif plant_name == "Amla":
            uses = "Boost immunity, digestion improvement"
            benefits = "Rich in Vitamin C and antioxidants"

        elif plant_name == "Ashwagandha":
            uses = "Stress relief, anxiety control"
            benefits = "Improves brain function and stamina"

        elif plant_name == "Avacado":
            uses = "Heart health, nutrition support"
            benefits = "Rich in healthy fats and vitamins"

        elif plant_name == "Betel":
            uses = "Digestive aid, oral health"
            benefits = "Antibacterial and improves digestion"

        elif plant_name == "Curry_Leaf":
            uses = "Hair growth, digestion"
            benefits = "Rich in iron and antioxidants"

        elif plant_name == "Henna":
            uses = "Hair coloring, cooling effect"
            benefits = "Promotes scalp health"

        elif plant_name == "Hibiscus":
            uses = "Hair growth, blood pressure control"
            benefits = "Improves hair strength and heart health"

        elif plant_name == "Jasmine":
            uses = "Relaxation, stress relief"
            benefits = "Improves sleep and mood"

        elif plant_name == "Lemon":
            uses = "Digestion, detox"
            benefits = "High Vitamin C and boosts immunity"

        elif plant_name == "Mint":
            uses = "Digestion, cooling effect"
            benefits = "Relieves stomach issues"

        elif plant_name == "Nagadali":
            uses = "Traditional herbal medicine"
            benefits = "Used in folk remedies"

        elif plant_name == "Neem":
            uses = "Antibacterial, skin treatment"
            benefits = "Purifies blood and boosts immunity"

        elif plant_name == "Pappaya":
            uses = "Digestion, skin care"
            benefits = "Rich in enzymes and vitamins"

        elif plant_name == "Rose":
            uses = "Skin care, relaxation"
            benefits = "Improves skin glow and reduces stress"

        elif plant_name == "Sapota":
            uses = "Energy booster, digestion"
            benefits = "Rich in natural sugars and nutrients"

        elif plant_name == "Tulasi":
            uses = "Cold, cough, immunity"
            benefits = "Powerful antioxidant and immunity booster"

        else:
            uses = "No data available"
            benefits = "No data available"

        return plant_name, uses, benefits, confidence

    except Exception as e:
        print("❌ Prediction Error:", e)
        return "Error", "Prediction failed", str(e), 0.0