$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$addresses = @(Get-NetIPAddress -AddressFamily IPv4 |
  Where-Object {
    $_.IPAddress -notlike "127.*" -and
    $_.IPAddress -notlike "169.254.*" -and
    $_.IPAddress -notlike "192.168.56.*" -and
    $_.InterfaceAlias -notmatch "VirtualBox|vEthernet|Hyper-V|WSL|Loopback|Bluetooth"
  } |
  Select-Object -ExpandProperty IPAddress -Unique)

if (-not $env:PORT_HOSTA) {
  $env:PORT_HOSTA = "8080"
}
$env:LAN_ADRESY = ($addresses -join ",")

foreach ($address in $addresses) {
  Write-Host "Adres w sieci lokalnej: http://${address}:$($env:PORT_HOSTA)"
}
if ($addresses.Count -eq 0) {
  Write-Host "Nie znaleziono adresu IPv4 poza pętlą zwrotną."
}

$dockerReady = $false
if (Get-Command docker -ErrorAction SilentlyContinue) {
  $previousPreference = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  docker info --format "{{.ServerVersion}}" 1>$null 2>$null
  if ($LASTEXITCODE -eq 0) {
    $dockerReady = $true
  }
  $ErrorActionPreference = $previousPreference
}
if ($dockerReady) {
  docker compose up --build
  exit $LASTEXITCODE
}

Write-Host "Silnik Docker nie działa. Start lokalny: SQLite, strona i API na 0.0.0.0:$($env:PORT_HOSTA)."
$dist = Join-Path $root "frontend\dist"
if (-not (Test-Path (Join-Path $dist "index.html"))) {
  Write-Host "Brak frontend\dist. W katalogu frontend uruchom npm ci oraz npm run build."
  exit 1
}
$env:STRONA_KATALOG = $dist
$accountDatabase = Join-Path $root "backend\pliki\weryfikacja\aplikacja.db"
$plainDatabase = Join-Path $root "backend\pliki\aplikacja.db"
if (-not $env:DATABASE_URL -and (Test-Path $accountDatabase) -and -not (Test-Path $plainDatabase)) {
  $env:PLIKI_KATALOG = Join-Path $root "backend\pliki\weryfikacja"
  $env:DATABASE_URL = "sqlite:///" + ($accountDatabase.Replace("\", "/"))
  Write-Host "Baza lokalna: $accountDatabase"
}
if (-not $env:CD_WORKER) {
  $env:CD_WORKER = "1"
}
$env:PYTHONPATH = "$root;$root\backend"
Set-Location (Join-Path $root "backend")
python -m uvicorn app.main:app --host 0.0.0.0 --port $env:PORT_HOSTA
