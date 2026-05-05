from django.urls import path
from . import views

urlpatterns = [

path('', views.index, name="index"),
path('login/', views.user_login, name='login'),
path('register/', views.register, name='register'),
path('user/', views.userhome, name='userhome'),
path('logout/', views.logout, name='logout'),
path('upload/', views.upload_predict, name='upload'),
path('train_model/', views.train_model_view, name='train_model'),
path('profile/', views.view_profile, name='profile'),
path('history/', views.prediction_history, name='history'),
]