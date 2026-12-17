<#
.SYNOPSIS
Build MY CODER Windows executable using PyInstaller inside the project virtual environment.
#>
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    & "$ProjectRoot\.venv\Scripts\pyinstaller.exe" --noconfirm --clean "$ProjectRoot\packaging\mycoder.spec"
    Write-Output "Build complete: $ProjectRoot\dist\MyCoder\MyCoder.exe"
}
finally {
    Pop-Location
}
