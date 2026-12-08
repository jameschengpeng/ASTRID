# ASTRID's launcher for Windows, started by "Start ASTRID (Windows).bat" (Windows PowerShell 5.1).
#
# First start: downloads uv (Astral's installer, one program, checked against the SHA-256 in pins.txt), which
# installs its own Python and the packages pinned in requirements-lock.txt into one folder, %LOCALAPPDATA%\ASTRID;
# a self-test fits a small synthetic recording and checks the window's parts; then the window opens.
# Later starts: the window opens directly (no download, also offline). A new version of the app (other pins, lock,
# launcher or package) sets up a fresh environment once, from uv's cache.
# Nothing outside that folder changes: no administrator rights, no PATH or registry entries, any other Python is
# left alone. Deleting the folder uninstalls everything.
#
# For tests: ASTRID_APP_HOME sets another folder; ASTRID_LAUNCH=smoke runs the window's smoke test instead of
# opening it, ASTRID_LAUNCH=none stops before opening it; ASTRID_COPY_MSVCP=1 adds the C++ runtime as on a
# computer without it.

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-StrictMode -Version 2
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }     # folder names with accents

$Support = if ($env:ASTRID_SUPPORT) { $env:ASTRID_SUPPORT.TrimEnd('\') } else { $PSScriptRoot }
$AppHome = if ($env:ASTRID_APP_HOME) { $env:ASTRID_APP_HOME } else { Join-Path $env:LOCALAPPDATA 'ASTRID' }
$LogDir = Join-Path $AppHome 'logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir ('setup-{0}.log' -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
$LockDir = Join-Path $AppHome 'setup.lock'
$script:HoldLock = $false

function Say([string]$Text) {
    Write-Host $Text
    Add-Content -LiteralPath $Log -Value ('{0} {1}' -f (Get-Date -Format 'HH:mm:ss'), $Text) -Encoding UTF8
}

function Fail([string]$Text) {
    Say ''
    Say "ASTRID could not be set up: $Text"
    Say "The messages are saved in $Log"
    if ($script:HoldLock) { Remove-Item -LiteralPath $LockDir -Recurse -Force -ErrorAction SilentlyContinue }
    exit 1
}

function Invoke-Native([string]$Program, [string[]]$Arguments) {
    # runs a program, shows its messages and saves them in the log; returns its exit code
    Add-Content -LiteralPath $Log -Value ('  > {0} {1}' -f $Program, ($Arguments -join ' ')) -Encoding UTF8
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'          # a program's messages on stderr are not errors of this script
    try {
        & $Program @Arguments 2>&1 | ForEach-Object {
            $line = "$_"
            Write-Host $line
            Add-Content -LiteralPath $Log -Value ('  ' + $line) -Encoding UTF8
        }
        return $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $old
    }
}

try {
    # ------------------------------------------------------------------------------------------- a clean start
    # settings of other Python installations would reach ASTRID's Python and its window: they are cleared, on every
    # start; of uv's own settings, only those for package indexes and certificates are kept
    foreach ($v in 'PYTHONHOME', 'PYTHONPATH', 'PYTHONSTARTUP', 'PYTHONEXECUTABLE', 'PYTHONUSERBASE', 'VIRTUAL_ENV',
                   'CONDA_PREFIX', 'TCL_LIBRARY', 'TK_LIBRARY', 'TIX_LIBRARY') {
        Remove-Item -LiteralPath "Env:$v" -ErrorAction SilentlyContinue
    }
    foreach ($item in @(Get-ChildItem Env: | Where-Object { $_.Name -like 'UV_*' })) {
        if ($item.Name -notmatch '^UV_(INDEX.*|DEFAULT_INDEX|EXTRA_INDEX_URL|INSECURE_HOST|HTTP_TIMEOUT|SYSTEM_CERTS|NATIVE_TLS)$') {
            Remove-Item -LiteralPath ('Env:' + $item.Name) -ErrorAction SilentlyContinue
        }
    }

    # ------------------------------------------------------------------------------------------- what to install
    $Pins = @{}
    foreach ($line in Get-Content -LiteralPath (Join-Path $Support 'pins.txt')) {
        if ($line -match '^\s*([A-Z0-9_]+)=(.*)$') { $Pins[$Matches[1]] = $Matches[2].Trim() }
    }
    foreach ($k in 'UV_VERSION', 'UV_URL_WINDOWS', 'UV_SHA256_WINDOWS', 'PYTHON_WINDOWS') {
        if (-not $Pins.ContainsKey($k)) { Fail "pins.txt has no $k." }
    }
    $Lock = Join-Path $Support 'requirements-lock.txt'
    $Wheel = Get-ChildItem -LiteralPath $Support -Filter 'astrid_demix-*.whl' | Select-Object -First 1
    if ($Wheel) {
        $Package = $Wheel.FullName
        $PackageFiles = @($Wheel.FullName)
    } else {
        # a copy of the repository (a clone or its zip): the package is two folders up
        $Repo = Split-Path -Parent (Split-Path -Parent $Support)
        if (-not (Test-Path -LiteralPath (Join-Path $Repo 'pyproject.toml'))) {
            Fail 'the package is missing. Unzip the whole folder, then start ASTRID from the unzipped folder.'
        }
        $Package = $Repo
        $PackageFiles = @(Join-Path $Repo 'pyproject.toml') + @(Get-ChildItem -LiteralPath (Join-Path $Repo 'src\astrid') -Recurse -Filter '*.py' |
            Sort-Object FullName | ForEach-Object { $_.FullName })
    }
    # the environment's key: what it was built from (the pins, the lock, this script, the package)
    $parts = foreach ($f in @((Join-Path $Support 'pins.txt'), $Lock, (Join-Path $Support 'launch.ps1')) + $PackageFiles) {
        '{0} {1}' -f (Split-Path -Leaf $f), (Get-FileHash -LiteralPath $f -Algorithm SHA256).Hash
    }
    $KeyFile = Join-Path $LogDir 'key.txt'
    Set-Content -LiteralPath $KeyFile -Value ($parts -join "`n") -Encoding UTF8
    $Key = (Get-FileHash -LiteralPath $KeyFile -Algorithm SHA256).Hash.Substring(0, 16).ToLower()
    Remove-Item -LiteralPath $KeyFile -Force
    $EnvDir = Join-Path $AppHome "envs\$Key"
    $Python = Join-Path $EnvDir 'Scripts\python.exe'
    $Stamp = Join-Path $EnvDir 'astrid-ready.txt'
    # matplotlib's settings and font cache of the environment's own, apart from other matplotlib installations
    $env:MPLCONFIGDIR = Join-Path $EnvDir 'matplotlib'

    function Open-Window {
        $env:ASTRID_APP_HOME = $AppHome
        if ($env:ASTRID_LAUNCH -eq 'smoke') {
            if ((Invoke-Native $Python @('-m', 'astrid.gui', '--smoke-test', (Join-Path $AppHome 'smoke'))) -ne 0) {
                Fail 'the window''s smoke test failed.'
            }
            Say 'The window''s smoke test passed.'
            exit 0
        }
        if ($env:ASTRID_LAUNCH -eq 'none') { exit 0 }
        Say 'Opening the ASTRID window...'
        if ((Invoke-Native $Python @('-I', (Join-Path $Support 'open_window.py'))) -ne 0) {
            Fail 'the ASTRID window did not start (its messages are above).'
        }
    }

    # ------------------------------------------------------------------------------------------- later starts
    if ((Test-Path -LiteralPath $Stamp) -and (Test-Path -LiteralPath $Python)) {
        Say "ASTRID is set up ($EnvDir)."
        Open-Window
        exit 0
    }

    # ------------------------------------------------------------------------------------------- the first start
    try {
        New-Item -ItemType Directory -Path $LockDir -ErrorAction Stop | Out-Null
    } catch {
        $age = (Get-Date) - (Get-Item -LiteralPath $LockDir).CreationTime
        if ($age.TotalMinutes -lt 30) {
            Say 'ASTRID is being set up by another start. Wait until that window has finished, then start ASTRID again.'
            Say "(If no other window is setting ASTRID up, delete the folder $LockDir and start again.)"
            exit 1
        }
        Remove-Item -LiteralPath $LockDir -Recurse -Force
        New-Item -ItemType Directory -Path $LockDir | Out-Null
    }
    $script:HoldLock = $true
    Say 'Setting up ASTRID. This happens once (and again after an update): it downloads about 160 MB and takes a'
    Say "few minutes. Everything goes into $AppHome."
    Say '(On Windows 10, if the text stops moving after a click in this window, press Esc.)'
    Say ''

    # uv and the downloads go through this computer's proxy, if it has one (uv itself reads only HTTPS_PROXY)
    if (-not ($env:HTTPS_PROXY -or $env:ALL_PROXY)) {
        try {
            $target = [uri]'https://pypi.org/simple/'
            $proxy = [System.Net.WebRequest]::GetSystemWebProxy().GetProxy($target)
            if ($proxy -and $proxy.AbsoluteUri -ne $target.AbsoluteUri) {
                $env:HTTPS_PROXY = $proxy.AbsoluteUri
                $env:HTTP_PROXY = $proxy.AbsoluteUri
                Say "Using this computer's proxy, $($proxy.Authority)"
            }
            [System.Net.WebRequest]::DefaultWebProxy.Credentials = [System.Net.CredentialCache]::DefaultCredentials
        } catch { }
    }

    $UvDir = Join-Path $AppHome ('uv\' + $Pins.UV_VERSION)
    $Uv = Join-Path $UvDir 'uv.exe'
    if (Test-Path -LiteralPath $Uv) {
        & $Uv --version *> $null
        if ($LASTEXITCODE -ne 0) { Remove-Item -LiteralPath $UvDir -Recurse -Force }      # a broken earlier download
    }
    if (-not (Test-Path -LiteralPath $Uv)) {
        Say "Step 1 of 4: downloading uv $($Pins.UV_VERSION), the installer (about 20 MB)"
        $Download = Join-Path $AppHome 'download'
        if (Test-Path -LiteralPath $Download) { Remove-Item -LiteralPath $Download -Recurse -Force }
        New-Item -ItemType Directory -Force -Path $Download | Out-Null
        $Zip = Join-Path $Download 'uv.zip'
        try {
            [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        } catch { }
        try {
            Invoke-WebRequest -Uri $Pins.UV_URL_WINDOWS -OutFile $Zip -UseBasicParsing
        } catch {
            Fail "the download of uv failed ($($_.Exception.Message)). Check the internet connection and start ASTRID again."
        }
        $got = (Get-FileHash -LiteralPath $Zip -Algorithm SHA256).Hash.ToLower()
        if ($got -ne $Pins.UV_SHA256_WINDOWS.ToLower()) {
            Fail "the downloaded uv is not the expected file (its SHA-256 is $got). Start ASTRID again; if this repeats, the download is being changed on its way."
        }
        $Unpacked = Join-Path $Download 'uv'
        Expand-Archive -LiteralPath $Zip -DestinationPath $Unpacked -Force
        New-Item -ItemType Directory -Force -Path $UvDir | Out-Null
        Move-Item -LiteralPath (Join-Path $Unpacked 'uv.exe') -Destination $Uv -Force       # in place only when whole
        Remove-Item -LiteralPath $Download -Recurse -Force
        if (-not (Test-Path -LiteralPath $Uv)) { Fail 'uv.exe is not where the download should have put it.' }
    } else {
        Say "Step 1 of 4: uv $($Pins.UV_VERSION) is already here"
    }

    # uv works only inside the app's folder, with its own Python, whatever this computer's settings
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $AppHome 'python'
    $env:UV_CACHE_DIR = Join-Path $AppHome 'cache'
    $env:UV_NO_CONFIG = '1'
    $env:UV_MANAGED_PYTHON = '1'
    $env:UV_PYTHON_DOWNLOADS = 'automatic'
    $env:UV_PYTHON_INSTALL_REGISTRY = '0'

    function Invoke-Uv([string]$What, [string[]]$UvArgs) {
        Say $What
        $code = Invoke-Native $Uv $UvArgs
        if ($code -ne 0 -and -not $env:UV_SYSTEM_CERTS) {
            Say '  Trying again with this computer''s own certificates (needed on some institutional networks)'
            $env:UV_SYSTEM_CERTS = '1'
            $code = Invoke-Native $Uv $UvArgs
        }
        if ($code -ne 0) {
            Fail "$($What.Trim()) did not work (uv's exit code $code; its messages are above). Check the internet connection and start ASTRID again."
        }
    }

    Invoke-Uv 'Step 2 of 4: installing Python (about 30 MB)' @('python', 'install', $Pins.PYTHON_WINDOWS, '--no-bin', '--no-registry')
    if (Test-Path -LiteralPath $EnvDir) { Remove-Item -LiteralPath $EnvDir -Recurse -Force }
    Invoke-Uv 'Step 3 of 4: making ASTRID''s environment' @('venv', $EnvDir, '--python', $Pins.PYTHON_WINDOWS, '--quiet')
    Invoke-Uv '            installing the packages (about 110 MB)' @('pip', 'sync', '--python', $Python, $Lock)
    Invoke-Uv '            installing ASTRID' @('pip', 'install', '--python', $Python, '--no-deps', '--reinstall-package', 'astrid-demix', $Package)

    # Microsoft's C++ runtime (msvcp140.dll): Numba's compiled parts need it, and Windows has it only once some
    # program has installed it. Without it, or with an older one, the copy that llvmlite brings goes next to
    # ASTRID's Python, which Windows searches first.
    $cfg = Get-Content -LiteralPath (Join-Path $EnvDir 'pyvenv.cfg') -Encoding UTF8 | Where-Object { $_ -match '^\s*home\s*=' } | Select-Object -First 1
    $BaseDir = ($cfg -replace '^\s*home\s*=\s*', '').Trim()
    function Get-DllVersion([string]$Path) {
        $v = (Get-Item -LiteralPath $Path).VersionInfo
        [version]('{0}.{1}.{2}.{3}' -f $v.FileMajorPart, $v.FileMinorPart, $v.FileBuildPart, $v.FilePrivatePart)
    }
    $bundled = @(Get-ChildItem -LiteralPath (Join-Path $EnvDir 'Lib\site-packages') -Directory -Filter '*.libs' |
        ForEach-Object { Get-ChildItem -LiteralPath $_.FullName -Filter 'msvcp140-*.dll' } |
        Sort-Object { Get-DllVersion $_.FullName } -Descending)
    $System = Join-Path $env:SystemRoot 'System32\msvcp140.dll'
    $Ours = Join-Path $BaseDir 'msvcp140.dll'
    if ($bundled.Count -gt 0 -and (Test-Path -LiteralPath $BaseDir)) {
        $best = Get-DllVersion $bundled[0].FullName
        $have = if (Test-Path -LiteralPath $System) { Get-DllVersion $System } else { $null }
        if ($env:ASTRID_COPY_MSVCP -eq '1' -or $null -eq $have -or $have -lt $best) {
            Copy-Item -LiteralPath $bundled[0].FullName -Destination $Ours -Force
            Say "            adding Microsoft's C++ runtime $best for ASTRID's Python (this computer has $(if ($have) { $have } else { 'none' }))"
        } elseif (Test-Path -LiteralPath $Ours) {
            Remove-Item -LiteralPath $Ours -Force                                          # the system's is newer
        }
    }

    Say 'Step 4 of 4: checking the installation on a small synthetic recording (about a minute)'
    $env:ASTRID_APP_HOME = $AppHome
    if ((Invoke-Native $Python @('-m', 'astrid.gui', '--self-test')) -ne 0) { Fail 'the self-test failed (its message is above).' }

    Set-Content -LiteralPath $Stamp -Value ("set up {0} from:`n{1}" -f (Get-Date -Format s), ($parts -join "`n")) -Encoding UTF8
    # the app's own "astrid" command, for the command lines the window writes (it follows updates)
    Set-Content -LiteralPath (Join-Path $AppHome 'astrid.cmd') -Encoding ASCII -Value @(
        '@echo off', "`"%~dp0envs\$Key\Scripts\python.exe`" -m astrid %*")
    foreach ($old in @(Get-ChildItem -LiteralPath (Join-Path $AppHome 'envs') -Directory)) {
        if ($old.Name -ne $Key -and $old.Name -match '^[0-9a-f]{16}$') {
            Remove-Item -LiteralPath (Join-Path $old.FullName 'astrid-ready.txt') -Force -ErrorAction SilentlyContinue
            Remove-Item -LiteralPath $old.FullName -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
    Remove-Item -LiteralPath $LockDir -Recurse -Force -ErrorAction SilentlyContinue
    $script:HoldLock = $false
    Say ''
    Say 'ASTRID is set up. From now on, "Start ASTRID (Windows)" opens the window directly.'
    Open-Window
    exit 0
} catch {
    Fail ("{0} (line {1})" -f $_.Exception.Message, $_.InvocationInfo.ScriptLineNumber)
}
