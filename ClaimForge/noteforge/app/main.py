from fastapi import FastAPI

from noteforge.app.routes import router

app = FastAPI(title="NoteForge", version="0.1.0")
app.include_router(router)
