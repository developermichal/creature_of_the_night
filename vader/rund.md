
Krok 3: Odpalenie całości (jutro w 2 komendach)

1. Uruchom kontenery w tle:bash
docker compose up -d --build
Używaj kodu z rozwagą.
2. Pobierz model gemma2:9b do kontenera Ollamy (robisz to tylko raz, zapisze się w wolumenie ollama_data):bash
docker exec -it ollama ollama pull gemma2:9b
Używaj kodu z rozwagą.

Jak przetestować?

Wpisujesz w przeglądarkę lub curl:
bash
curl -G "http://localhost:8000/vader" --data-urlencode "text=ej sory ze tak puzno ale nie dam rady dzisij wpasc"
Używaj kodu z rozwagą.
Dostajesz czysty JSON z gotową odpowiedzią Lorda Sithów. Wszystko siedzi w kontenerach, nie zaśmieca Ci systemu i możesz to włączać lub wyłączać jednym docker compose up/down.
Daj znać jutro, jak poszło odpalenie docker compose — jeśli będziesz chciał dodać automatyczne pobieranie modelu przy starcie kontenera (żeby nie trzeba było wpisywać docker exec), możemy dopisać prosty entrypoint.
Odpowiedzi wygenerowane przez AI mogą zawierać błędy. Więcej informacji

super :)

Powodzenia jutro z odpalaniem kontenerów i niech Moc będzie z Twoim RTX-em! Dobrej nocy.
Gdyby jutro przy stawianiu docker-compose wyskoczył jakiś błąd ze sterownikami GPU albo chciałbyś dorzucić automatyczne pobieranie modelu przy starcie kontenera, daj znać — od razu to ogarniemy.
Odpowiedzi wygenerowane przez AI mogą zawierać błędy. Więcej informacji
