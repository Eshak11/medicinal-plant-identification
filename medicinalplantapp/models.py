from django.db import models


# 👤 User Registration
class UserRegister(models.Model):

    username = models.CharField(max_length=100)
    email = models.EmailField()
    password = models.CharField(max_length=100)
    mobile = models.CharField(max_length=15)
    address = models.TextField()

    def __str__(self):
        return self.username


# 📷 Plant Image Upload
class PlantImage(models.Model):

    user = models.CharField(max_length=100)
    image = models.ImageField(upload_to="plant_images/")

    def __str__(self):
        return self.user


# 🌿 Medicinal Plant Prediction
class PlantPrediction(models.Model):

    user = models.CharField(max_length=100)

    # Image
    image = models.ImageField(upload_to='plant_images/')

    # Prediction Output
    plant_name = models.CharField(max_length=100)

    # Information
    medicinal_uses = models.TextField()
    benefits = models.TextField()

    # Confidence Score
    confidence = models.FloatField(default=0.0)

    # Timestamp
    date = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.plant_name