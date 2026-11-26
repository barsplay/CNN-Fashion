import io
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates


# --- Пути проекта ---

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "fashion_mnist_cnn.keras"
CLASSES_PATH = BASE_DIR / "classes.json"
TEMPLATES_DIR = BASE_DIR / "templates"
UPLOADS_DIR = BASE_DIR / "uploads"



app = FastAPI(
    title="Fashion-MNIST Classifier",
    version="1.0.0",
    description="Классификация одежды по изображению.",
)


# --- Загрузка модели и классов ---

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False,
)

with CLASSES_PATH.open(encoding="utf-8") as file:
    CLASSES = json.load(file)

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

app.mount(
    "/uploads",
    StaticFiles(directory=str(UPLOADS_DIR)),
    name="uploads",
)


# --- Предобработка изображения ---

def preprocess(image_bytes: bytes) -> np.ndarray:
    """
    Преобразует изображение в массив формы (1, 28, 28, 1).
    Всегда инвертирует изображение.
    """

    try:
        with Image.open(io.BytesIO(image_bytes)) as original:
            original = ImageOps.exif_transpose(original)

            rgba = original.convert("RGBA")

            background = Image.new(
                "RGBA",
                rgba.size,
                "white",
            )

            image = Image.alpha_composite(
                background,
                rgba,
            ).convert("L")

    except (OSError, ValueError) as error:
        raise ValueError("Не удалось прочитать изображение.") from error

    # Проверяем, что изображение не является однотонным.
    if image.getextrema()[0] == image.getextrema()[1]:
        raise ValueError("Изображение пустое или однотонное.")

    # Всегда инвертируем изображение.
    image = ImageOps.invert(image)

    # Приводим изображение к размеру 28x28.
    image = ImageOps.pad(
        image,
        (28, 28),
        method=Image.Resampling.LANCZOS,
        color=0,
    )

    # Нормализация и добавление размерностей.
    array = np.asarray(image, dtype=np.float32)

    return array[None, ..., None] / 255.0


# --- Сохранение изображений ---

def save_uploaded_image(image_bytes: bytes) -> str:
    """Сохраняет оригинальное изображение в папку uploads."""

    extensions = {
        "JPEG": ".jpg",
        "PNG": ".png",
        "WEBP": ".webp",
        "BMP": ".bmp",
        "GIF": ".gif",
        "TIFF": ".tiff",
    }

    with Image.open(io.BytesIO(image_bytes)) as image:
        extension = extensions.get(image.format, ".img")

    # Создаём папку, если её ещё нет.
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

    # Генерируем уникальное имя файла.
    filename = f"{uuid4().hex}{extension}"

    image_path = UPLOADS_DIR / filename

    # Сохраняем оригинальное изображение.
    image_path.write_bytes(image_bytes)

    return filename


# --- Классификация ---

def predict(x: np.ndarray) -> dict:
    """Выполняет предсказание и возвращает вероятности классов."""

    probabilities = model(x, training=False).numpy()[0]

    if len(probabilities) != len(CLASSES):
        raise RuntimeError(
            "Количество выходов модели не совпадает "
            "с количеством классов."
        )

    index = int(np.argmax(probabilities))

    return {
        "class": CLASSES[index],
        "index": index,
        "confidence": float(probabilities[index]),
        "probabilities": {
            name: float(probability)
            for name, probability in zip(CLASSES, probabilities)
        },
    }


# --- HTML-интерфейс ---

def render_page(
    request: Request,
    result: dict | None = None,
    error: str | None = None,
    image_url: str | None = None,
) -> HTMLResponse:
    """Формирует HTML-страницу с результатом или ошибкой."""

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "result": result,
            "error": error,
            "image_url": image_url,
        },
    )


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return render_page(request)


@app.post("/", response_class=HTMLResponse)
def index_post(
    request: Request,
    file: UploadFile = File(...),
):
    if not file.filename:
        return render_page(
            request,
            error="Файл не выбран.",
        )

    try:
        # Читаем загруженное изображение.
        content = file.file.read()

        # Предобработка изображения.
        x = preprocess(content)

        # Сохраняем оригинал на сервере.
        filename = save_uploaded_image(content)

        # Формируем ссылку на изображение.
        image_url = f"/uploads/{filename}"

        # Выполняем классификацию.
        result = predict(x)

    except ValueError as error:
        return render_page(
            request,
            error=str(error),
        )

    return render_page(
        request,
        result=result,
        image_url=image_url,
    )


@app.post("/api/predict")
def api_predict(
    file: UploadFile = File(...),
):
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Файл не выбран.",
        )

    try:
        # Читаем изображение.
        content = file.file.read()

        # Предобработка.
        x = preprocess(content)

        # Сохраняем оригинал на сервере.
        save_uploaded_image(content)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    # Возвращаем результат классификации.
    return predict(x)