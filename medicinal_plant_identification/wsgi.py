import os

from django.core.wsgi import get_wsgi_application

# ✅ Updated project name
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'medicinal_plant_identification.settings')

application = get_wsgi_application()