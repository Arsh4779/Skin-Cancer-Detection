"""JSON endpoints for the React interface."""
import json

from django.conf import settings
from django.http import JsonResponse
from django.views.decorators.http import require_GET, require_POST

from .model_service import classify, load_classifier


@require_GET
def health(request):
    model_ready = (settings.MODEL_DIR / "skin_cancer_model.keras").is_file() and (settings.MODEL_DIR / "model_config.json").is_file()
    return JsonResponse({"status": "ok", "model_ready": model_ready})


@require_POST
def predict_image(request):
    upload = request.FILES.get("image")
    if upload is None:
        return JsonResponse({"error": "Choose an image to analyze."}, status=400)
    if upload.size == 0:
        return JsonResponse({"error": "The selected file is empty."}, status=400)
    if upload.size > settings.MAX_UPLOAD_BYTES:
        return JsonResponse({"error": "Image must be 10 MB or smaller."}, status=413)
    try:
        result = classify(upload, str(settings.MODEL_DIR))
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except (FileNotFoundError, OSError, json.JSONDecodeError) as exc:
        return JsonResponse({"error": str(exc)}, status=503)
    return JsonResponse(result)
