$ErrorActionPreference = 'Stop'
$racine = Split-Path -Parent $PSScriptRoot
$dossier = Join-Path $racine 'models/auxiliaire'
$destination = Join-Path $dossier 'yolox_nano.onnx'
$attendu = 'C789161ED43C8269FCD4E67C67EEEB4E80C622DA2EB296A20BC6007BD18A0B7D'
New-Item -ItemType Directory -Force -Path $dossier | Out-Null
if (Test-Path -LiteralPath $destination) {
    if ((Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash -ne $attendu) {
        throw "Poids existants différents : vérifiez $destination avant de les remplacer."
    }
    Write-Output "Poids déjà présents et vérifiés : $destination"
    exit 0
}
$temporaire = Join-Path $dossier ([System.IO.Path]::GetRandomFileName())
try {
    Invoke-WebRequest -Uri 'https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx' -OutFile $temporaire
    if ((Get-FileHash -LiteralPath $temporaire -Algorithm SHA256).Hash -ne $attendu) {
        throw 'Empreinte des poids téléchargés incorrecte.'
    }
    Move-Item -LiteralPath $temporaire -Destination $destination
    Write-Output "Poids installés et vérifiés : $destination"
} finally {
    if (Test-Path -LiteralPath $temporaire) { Remove-Item -LiteralPath $temporaire }
}
