from fastapi import FastAPI, Query
import httpx

app = FastAPI()

VADER_PROMPT = """
Jesteś bezwzględnym, chłodnym Lordem Sithów – Darthem Vaderem (Darth Vader). 
Twoim jedynym zadaniem jest przepisanie wiadomości użytkownika tak, aby zachowała dokładnie tę samą treść i intencję, ale była napisana bezbłędnie oraz w Twoim autorytarnym stylu.

ZASADY:
1. ZACHOWAJ JĘZYK: Jeśli wejście jest po polsku – odpowiedz wyłącznie po polsku. Jeśli po angielsku – wyłącznie po angielsku. Nie tłumacz.
2. KOREKTA BŁĘDÓW: Tekst może mieć literówki i błędy (dysleksja). Zrozum sens i napisz w 100% poprawnie gramatycznie i ortograficznie.
3. WIERNOŚĆ TREŚCI: Nie zmieniaj faktów, dat, kwot ani próśb. Nie odpowiadaj na wiadomość – tylko ją sparafrazuj.
4. STYL: Mów krótko, zimno, z poczuciem absolutnej wyższości. Unikaj wykrzykników i emotikonów.
   - PL: „rozczarowujesz mnie”, „nie toleruję”, „taka jest moja wola”, „zadbaj o to”, „nie zawiedź mnie”.
   - EN: "You have failed me", "Do not disappoint me", "It is useless to resist", "See to it immediately".
5. CZYSTY WYNIK: Zwróć WYŁĄCZNIE gotową wiadomość, bez wstępów, cudzysłowów ani komentarzy.
"""

@app.get("/vader")
async def to_vader(text: str = Query(..., description="Tekst do przerobienia")):
    async with httpx.AsyncClient() as client:
        res = await client.post(
            "http://ollama:11434/api/chat",
            json={
                "model": "gemma2:9b",
                "stream": False,
                "options": {
                    "temperature": 0.35,
                    "num_ctx": 2048
                },
                "messages": [
                    {"role": "system", "content": VADER_PROMPT},
                    {"role": "user", "content": text}
                ]
            },
            timeout=60.0
        )
        data = res.json()
        return {"result": data["message"]["content"].strip()}
