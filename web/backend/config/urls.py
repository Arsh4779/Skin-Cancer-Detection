from django.urls import path

from prediction.views import health, predict_image

urlpatterns = [
    path("api/health/", health, name="health"),
    path("api/predict/", predict_image, name="predict"),
]
