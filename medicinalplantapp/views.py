from django.shortcuts import render, redirect
from django.core.files.storage import FileSystemStorage

from django.contrib import messages
from django.conf import settings
import os
import json

from .models import UserRegister, PlantPrediction
from .predict import predict_medicinal_plant


# 🌿 Home Page
def index(request):
    return render(request, 'index.html')


# 👤 Register
def register(request):
    if request.method == "POST":
        UserRegister.objects.create(
            username=request.POST['username'],
            email=request.POST['email'],
            password=request.POST['password'],
            mobile=request.POST['mobile'],
            address=request.POST['address']
        )
        messages.success(request, "Registration Successful")
        return redirect("login")

    return render(request, "register.html")


# 🔐 Login
def user_login(request):
    if request.method == "POST":
        user = request.POST['username']
        pwd = request.POST['password']

        if UserRegister.objects.filter(username=user, password=pwd).exists():
            request.session['user'] = user
            return redirect("userhome")
        else:
            messages.error(request, "Invalid Username or Password")

    return render(request, "login.html")


# 🏠 Dashboard
def userhome(request):
    if 'user' not in request.session:
        return redirect('login')

    return render(request, "userhome.html")


# 🚪 Logout
def logout(request):
    request.session.flush()
    return redirect('index')


# 👤 Profile
def view_profile(request):
    if 'user' not in request.session:
        return redirect('login')

    user = UserRegister.objects.get(username=request.session['user'])

    return render(request, 'view_profile.html', {
        'user': user
    })


# 📜 Prediction History
def prediction_history(request):
    if 'user' not in request.session:
        return redirect('login')

    user = request.session.get('user')

    data = PlantPrediction.objects.filter(user=user).order_by('-id')

    return render(request, 'history.html', {
        'data': data
    })


# 🌿 Upload & Predict (MAIN FUNCTION)
def upload_predict(request):

    result = None

    if request.method == "POST":

        if 'image' not in request.FILES:
            return render(request, "upload.html", {"result": None})

        img = request.FILES['image']

        # ✅ Save image
        fs = FileSystemStorage()
        filename = fs.save(img.name, img)

        # ✅ IMPORTANT: correct path
        file_path = fs.path(filename)

        print("DEBUG PATH:", file_path)  # 🔍 check path
        print("TYPE PASSED:", type(file_path))

        # ✅ CORRECT CALL
        plant_name, uses, benefits, confidence = predict_medicinal_plant(file_path)

        # ✅ SAVE
        PlantPrediction.objects.create(
            user=request.session.get('user', 'guest'),
            image=filename,
            plant_name=plant_name,
            medicinal_uses=uses,
            benefits=benefits,
            confidence=confidence
        )

        result = {
            "plant_name": plant_name,
            "medicinal_uses": uses,
            "benefits": benefits,
            "confidence": confidence,
            "image": filename
        }

    return render(request, "upload.html", {"result": result})


# 🧠 Train Model View
def train_model_view(request):

    train_acc = None
    val_acc = None
    show_graph = False

    if request.method == "POST":
        print("✅ Train button clicked")

        try:
            acc_path = os.path.join("models", "accuracy.json")

            if os.path.exists(acc_path):

                with open(acc_path) as f:
                    data = json.load(f)

                train_acc = round(data["train_accuracy"] * 100, 2)
                val_acc = round(data["validation_accuracy"] * 100, 2)

                show_graph = True
                messages.success(request, "Model results loaded successfully!")

            else:
                messages.error(request, "Model not trained yet!")

        except Exception as e:
            print("❌ ERROR:", e)
            messages.error(request, f"Error: {str(e)}")

    return render(request, "train_model.html", {
        "train_acc": train_acc,
        "val_acc": val_acc,
        "show_graph": show_graph
    })