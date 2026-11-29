# Proof tasks on Claude Fable 5.2 (Windows, PowerShell). The API key stays on this computer.
#   powershell -ExecutionPolicy Bypass -File agents\adaptive_buckets\fable_proofs\run_proof.ps1 -Action install            # once: the anthropic SDK
#   powershell -ExecutionPolicy Bypass -File agents\adaptive_buckets\fable_proofs\run_proof.ps1 -Action setkey             # once: saves ANTHROPIC_API_KEY for this Windows user
#   powershell -ExecutionPolicy Bypass -File agents\adaptive_buckets\fable_proofs\run_proof.ps1 -Action dry -Task T01_prop1_review   # request size and cost bound, sends nothing
#   powershell -ExecutionPolicy Bypass -File agents\adaptive_buckets\fable_proofs\run_proof.ps1 -Action start -Task T00_smoke         # in the background; the window stays free
#   powershell -ExecutionPolicy Bypass -File agents\adaptive_buckets\fable_proofs\run_proof.ps1 -Action status -Watch 60   # spend and runs (every 60 s)
#   powershell -ExecutionPolicy Bypass -File agents\adaptive_buckets\fable_proofs\run_proof.ps1 -Action followup -Run results\T01_prop1_review\20261129-101500 -Message "3단계를 더 자세히"
param(
    [ValidateSet("install", "setkey", "list", "dry", "start", "followup", "status")]
    [string]$Action = "status",
    [string]$Task = "",
    [string]$Run = "",
    [string]$Message = "",
    [string]$Effort = "",
    [double]$Budget = 90,
    [int]$Watch = 0,
    [string]$Python = "python"
)
$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Prove = Join-Path $Here "prove.py"
$Launch = Join-Path $Here "results\_launch"
$env:PYTHONIOENCODING = "utf-8"

function TaskPath([string]$t) {
    if (-not $t) { throw "give -Task (a file in tasks\ without .md, or a path)" }
    if (Test-Path $t) { return (Resolve-Path $t).Path }
    $p = Join-Path $Here "tasks\$t.md"
    if (Test-Path $p) { return $p }
    throw "task not found: $t"
}

function NeedKey {
    if (-not $env:ANTHROPIC_API_KEY) { $env:ANTHROPIC_API_KEY = [Environment]::GetEnvironmentVariable("ANTHROPIC_API_KEY", "User") }
    if (-not $env:ANTHROPIC_API_KEY) { throw "ANTHROPIC_API_KEY is not set. Run -Action setkey first." }
}

function Launch([string[]]$pyArgs, [string]$what) {
    NeedKey
    New-Item -ItemType Directory -Force $Launch | Out-Null
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    # Start-Process joins the arguments with spaces, so quote the paths
    $quoted = @("`"$Prove`"") + ($pyArgs | ForEach-Object { if ($_ -match '[\s"]') { "`"$_`"" } else { $_ } })
    $p = Start-Process -FilePath $Python -ArgumentList $quoted -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $Launch "$stamp.out.txt") -RedirectStandardError (Join-Path $Launch "$stamp.err.txt")
    Write-Host "started pid $($p.Id): $what"
    Write-Host "watch: powershell -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Action status -Watch 60"
}

switch ($Action) {
    "install" { & $Python -m pip install --upgrade "anthropic>=2.14" }
    "setkey" {
        $s = Read-Host "Claude API key (hidden)" -AsSecureString
        $b = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($s)
        try { $k = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($b) } finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($b) }
        if (-not $k.StartsWith("sk-ant-")) { Write-Warning "the key does not start with sk-ant-; saved anyway" }
        [Environment]::SetEnvironmentVariable("ANTHROPIC_API_KEY", $k, "User")
        $env:ANTHROPIC_API_KEY = $k
        Write-Host "saved ANTHROPIC_API_KEY for this Windows user (new windows see it too)"
    }
    "list" { & $Python $Prove list }
    "dry" {
        $a = @("run", (TaskPath $Task), "--dry-run", "--budget", "$Budget")
        if ($Effort) { $a += @("--effort", $Effort) }
        & $Python $Prove @a
    }
    "start" {
        $tp = TaskPath $Task
        $a = @("run", $tp, "--budget", "$Budget")
        if ($Effort) { $a += @("--effort", $Effort) }
        Launch $a $tp
    }
    "followup" {
        if (-not $Run) { throw "give -Run (a results\<task>\<time> folder)" }
        if (-not $Message) { throw "give -Message" }
        $rp = if (Test-Path $Run) { (Resolve-Path $Run).Path } else { (Resolve-Path (Join-Path $Here $Run)).Path }
        New-Item -ItemType Directory -Force $Launch | Out-Null
        $mf = Join-Path $Launch ("followup-" + (Get-Date -Format "yyyyMMdd-HHmmss") + ".txt")
        [IO.File]::WriteAllText($mf, $Message, (New-Object Text.UTF8Encoding $false))   # a file keeps Korean and quotes intact
        Launch @("followup", $rp, "--message-file", $mf, "--budget", "$Budget") $rp
    }
    "status" {
        while ($true) {
            & $Python $Prove status
            $err = Get-ChildItem $Launch -Filter "*.err.txt" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1
            if ($err -and $err.Length -gt 0) {
                Write-Host "-- last error output ($($err.Name)):"
                Get-Content $err.FullName -Tail 6 | ForEach-Object { Write-Host "   $_" }
            }
            if ($Watch -le 0) { break }
            Start-Sleep -Seconds $Watch
        }
    }
}
