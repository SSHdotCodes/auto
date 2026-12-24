param(
    [ValidateSet('detect','claude-code','codex','gemini','cursor','copilot','pi','opencode','hermes','all')][string]$Agent = 'detect',
    [ValidateSet('auto','cpu','cuda','cuda12','cuda-legacy','rocm')][string]$Backend = 'auto',
    [ValidateSet('','auto-0.4b-3','auto-150m-3','auto-3b-3','auto-0.4b-2','auto-200m-2','auto-200m-2-int4','auto-200m-2-int8')][string]$Model = ''
)
$ErrorActionPreference = 'Stop'
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host 'Installing uv from astral.sh to manage an isolated Python runtime…'
    Invoke-Expression (Invoke-RestMethod https://astral.sh/uv/install.ps1)
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}
& uv python install 3.13
if ($LASTEXITCODE -ne 0) { throw 'Python installation failed' }
$AutoPython = (& uv python find 3.13).Trim()
$AutoScript = Join-Path ([System.IO.Path]::GetTempPath()) ([System.IO.Path]::GetRandomFileName() + '.py')
try {
    Invoke-WebRequest https://auto.ssh.codes/install.py -OutFile $AutoScript
    $ModelArgs = @()
    if ($Model) { $ModelArgs = @('--model', $Model) }
    # -I: nothing else in the temporary folder can be imported.
    & $AutoPython -I $AutoScript --agent $Agent --backend $Backend @ModelArgs
    if ($LASTEXITCODE -ne 0) { throw 'Auto installation failed. See the message above.' }
} finally {
    Remove-Item $AutoScript -ErrorAction SilentlyContinue
}
