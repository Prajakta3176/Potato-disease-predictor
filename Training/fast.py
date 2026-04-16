from fastapi import FastAPI

app = FastAPI()
@app.get("/")
async def root():
    return {"message": "Hello World"}

async def home():
    return "This is the home page"

@app.get("/name/{name}")
async def get_name(name: str):
    return {"message": f"Hello {name}"}