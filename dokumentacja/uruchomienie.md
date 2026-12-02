# Uruchomienie

Ten plik mówi, jak wystawić aplikację w sieci lokalnej. Czyta się go bez innych notatek. Telefon i komputer mają być w tej samej sieci Wi-Fi. Tunelu na zewnątrz nie ma.

Jedyny port wystawiony na kartę sieciową to port strony, domyślnie `8080`. Jest zbindowany na `0.0.0.0`, nie tylko na `127.0.0.1`. Pod tym adresem jest strona i API. PostgreSQL zostaje w sieci kontenerów i nie ma opublikowanego portu.

W telefonie otwiera się adres postaci `http://<adres-ipv4-komputera>:8080`. Przy starcie ten adres jest wypisywany. Ciasteczko sesji nie ma flagi `Secure`, bo adres jest zwykłym HTTP. Zostają `HttpOnly` i `SameSite=Lax`.

## Docker Compose

Na komputerze, w katalogu repozytorium:

Windows:

```text
powershell -ExecutionPolicy Bypass -File .\uruchom.ps1
```

Linux albo macOS:

```text
sh uruchom.sh
```

Skrypt zbiera adresy IPv4 poza `127.0.0.0/8`, `169.254.0.0/16` oraz kartami VirtualBox, Hyper-V, WSL i Bluetooth. Wypisuje `http://adres:8080`, przekazuje je jako `LAN_ADRESY` i uruchamia `docker compose up --build`, gdy silnik Dockera odpowiada. Sam program `docker` w PATH, bez działającego silnika, nie wystarcza: skrypt Windows przechodzi wtedy na start lokalny.

Inny port:

```text
$env:PORT_HOSTA = "8080"
```

Potem ten sam skrypt. W kompozycji są trzy kontenery: `postgres`, `backend`, `frontend`. Strona jest nginx-em. `/cd/` jest przekazywane do backendu. Rozpoznawanie działa w procesie backendu i woła `rozpoznaj_zdjecie`. Wagi sieci są w obrazie, w `modul_ml/model_b_trening/wyniki/wagi.pt`. Katalog kresek i `hyg_v42.csv` są kopiowane z `dane_testowe` do `/repo/dane` w obrazie.

Pierwsze złożenie obrazu pobiera PyTorch w wersji CPU i jest długie. Kolejne starty używają już złożonego obrazu, dopóki kod się nie zmieni.

Zatrzymanie: `Ctrl+C`, potem `docker compose down`. Dane bazy i pliki zdjęć zostają w wolumenach `pgdata` i `pliki`. `docker compose down -v` kasuje te wolumeny.

Hasło operatora, na komputerze z działającą kompozycją:

```text
docker compose exec backend python -m app.operator ustaw-haslo --nazwa NAZWA --haslo HASLO
```

Polecenie nie wypisuje hasła.

## Zapora Windows

Gdy telefon nie otwiera strony, a adres jest wypisany i komputer odpowiada na nim lokalnie, zapora może blokować port. Jedna komenda, uruchamiana przez operatora w powłoce z uprawnieniem administratora:

```text
netsh advfirewall firewall add rule name="Gwiazdozbiory 8080" dir=in action=allow protocol=TCP localport=8080
```

Gdy port jest inny, w komendzie jest ten port. Komenda nie jest uruchamiana sama przez skrypt.

## Start bez Dockera

Gdy silnik Dockera nie odpowiada, `uruchom.ps1` startuje jeden proces Pythona na `0.0.0.0` i wybranym porcie. Baza jest plikiem SQLite. Jeśli istnieje tylko `backend/pliki/weryfikacja/aplikacja.db`, skrypt używa tego pliku. W przeciwnym razie baza to `backend/pliki/aplikacja.db`, chyba że ustawiono `DATABASE_URL`. Strona jest brana z `frontend/dist`. Najpierw, w katalogu `frontend`, trzeba mieć Node i wykonać `npm ci` oraz `npm run build`.

Ta ścieżka jest dla komputera bez Dockera. Układ z PostgreSQL i trzema kontenerami jest ścieżką z kompozycji. Rozpoznawanie i tak woła ten sam `rozpoznaj_zdjecie`, o ile proces ma zainstalowane zależności modułu i `CD_WORKER` nie jest wyłączony.

Wyłączenie kolejki: `CD_WORKER=0`. Wtedy zdjęcie zostaje w `W_KOLEJCE`.

`CD_STAND_IN=1` podstawia wynik bez sieci. Szerokość obrazu podzielna przez 3 rysuje Oriona, reszta 1 kończy się pustą nakładką, reszta 2 kończy się niedokończoną analizą po trzech podjęciach. Tej zmiennej nie ustawia kompozycja. Służy sprawdzeniu trzech zakończeń.

## Sprawdzenie, że port słucha

Na Windowsie:

```text
netstat -ano | findstr :8080
```

Wiersz nasłuchu ma mieć `0.0.0.0:8080`. Potem, z tego samego komputera, otworzyć wypisany adres LAN, nie tylko `127.0.0.1`. Wejście z telefonu zależy od sieci i zapory w miejscu uruchomienia.
