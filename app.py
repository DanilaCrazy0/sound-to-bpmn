from fastapi import FastAPI, Request, Form, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import os
from datetime import datetime
from audio_model import convert_to_wav, speech_to_text
from model_for_bpnm.model_bpmn import get_answer
import uvicorn
import shutil

app = FastAPI()

# Создаем директории для статических файлов
os.makedirs("static/bpmn_images", exist_ok=True)
os.makedirs("static/audio", exist_ok=True)

# Создание необходимых директорий
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Главная страница с формой ввода"""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/", response_class=HTMLResponse)
async def get_response(
        request: Request,
        user_input: str = Form(None),
        audio_file: UploadFile = File(None)
):
    """Обработка формы ввода"""
    error = None
    response_text = None
    image_path = None
    final_input = ""

    # Обработка аудио
    if audio_file and audio_file.filename:
        try:
            audio_data = await audio_file.read()
            if not audio_file.filename.lower().endswith('.wav'):
                audio_data = convert_to_wav(audio_data)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"audio_{timestamp}.wav"
            filepath = os.path.join("static", "audio", filename)

            with open(filepath, "wb") as f:
                f.write(audio_data)

            final_input = speech_to_text(filepath)
        except Exception as e:
            error = f"Ошибка обработки аудио: {str(e)}"

    # Обработка текста
    if user_input and user_input.strip():
        final_input += (" " + user_input.strip() if final_input else user_input.strip())

    if not final_input:
        error = "Пожалуйста, введите текст или запишите аудио"
    elif not error:
        try:
            # Получаем путь к изображению
            new_image_path = get_answer(final_input)
            response_text = "Диаграмма успешно создана!"
            image_path = f"/static/bpmn_images/{os.path.basename(new_image_path)}"
        except Exception as e:
            error = f"Ошибка генерации диаграммы: {str(e)}"
            # Очищаем возможные временные файлы
            for f in os.listdir("static/bpmn_images"):
                if f.startswith("temp_"):
                    os.remove(os.path.join("static/bpmn_images", f))

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "user_input": user_input or "",
            "response": response_text,
            "error": error,
            "image_path": image_path
        }
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)