<#
.SYNOPSIS
    Safely restores a Docker named volume from a verified backup archive with automatic rollback.

.DESCRIPTION
    Restores the Enterprise RAG Docker volume from a compressed tar.gz archive.
    Performs comprehensive pre-flight safety checks:
    - Scans archive entries for path traversal, symlinks, hardlinks, and special files.
    - Prompts for explicit confirmation before making changes.
    - Gracefully stops backend and frontend containers.
    - Creates a safety backup of the existing volume before wiping/replacing contents.
    - Extracts the archive into the volume and sets correct non-root permissions (raguser: 999).
    - Verifies post-restore filesystem integrity.
    - Implements automatic safety rollback: if extraction, permissions, or verification fails,
      the original volume state is automatically restored from the safety snapshot.
    - Ensures containers remain stopped if an unrecoverable failure occurs.

.PARAMETER ArchivePath
    Path to the .tar.gz backup archive to restore. (Required)

.PARAMETER VolumeName
    Name of the Docker volume to restore into. Default: "enterprise_rag_data".

.PARAMETER BackendContainer
    Name of the backend container. Default: "enterprise_rag_backend".

.PARAMETER FrontendContainer
    Name of the frontend container. Default: "enterprise_rag_frontend".

.PARAMETER BackupDir
    Directory where safety backups are saved before restoration. Default: "backups".

.PARAMETER Force
    Switch to bypass interactive confirmation (for non-interactive automation/testing).

.PARAMETER NoRestart
    Switch to prevent restarting services after restoration completes.

.EXAMPLE
    .\scripts\restore_volume.ps1 -ArchivePath "backups\rag_backup_enterprise_rag_data_20261113_184500.tar.gz"
    .\scripts\restore_volume.ps1 -ArchivePath "backups\my_backup.tar.gz" -Force
#>

[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)]
    [string]$ArchivePath,
    [string]$VolumeName = "enterprise_rag_data",
    [string]$BackendContainer = "enterprise_rag_backend",
    [string]$FrontendContainer = "enterprise_rag_frontend",
    [string]$BackupDir = "backups",
    [switch]$Force,
    [switch]$NoRestart,
    [string]$SimulateFailure = ""
)

$ErrorActionPreference = "Stop"

# State tracking for failure recovery and safe service lifecycle
$restoreSucceeded = $false
$rollbackAttempted = $false
$rollbackSucceeded = $false
$backendWasRunning = $false
$frontendWasRunning = $false
$SafetyPath = $null

# 1. Resolve and validate archive path
$ProjectRoot = (Get-Item $PSScriptRoot).Parent.FullName
if (-not [System.IO.Path]::IsPathRooted($ArchivePath)) {
    $ResolvedArchivePath = (Resolve-Path (Join-Path $ProjectRoot $ArchivePath) -ErrorAction SilentlyContinue).Path
    if (-not $ResolvedArchivePath) {
        $ResolvedArchivePath = (Resolve-Path $ArchivePath -ErrorAction SilentlyContinue).Path
    }
} else {
    $ResolvedArchivePath = (Resolve-Path $ArchivePath -ErrorAction SilentlyContinue).Path
}

if (-not $ResolvedArchivePath -or -not (Test-Path $ResolvedArchivePath)) {
    throw "Backup archive not found at: '$ArchivePath'"
}

# 2. Confirmation prompt and warning
Write-Host "=================================================================" -ForegroundColor Yellow
Write-Host "WARNING: Restore will OVERWRITE all data in volume '$VolumeName'!" -ForegroundColor Yellow
Write-Host "Target Volume:  $VolumeName" -ForegroundColor Yellow
Write-Host "Source Archive: $ResolvedArchivePath" -ForegroundColor Yellow
Write-Host "=================================================================" -ForegroundColor Yellow

if (-not $Force) {
    $confirmation = Read-Host "Are you sure you want to proceed with restoring this volume? (Type 'YES' to confirm)"
    if ($confirmation -ne "YES") {
        Write-Host "Restore operation cancelled by user." -ForegroundColor Red
        return
    }
}

# 3. Path Traversal & Strict Archive Member Validation (Pre-Scan before touching any services/storage)
Write-Host "`n[1/6] Verifying archive integrity and scanning for unsafe entries..." -ForegroundColor Cyan
$ArchiveDir = Split-Path -Parent $ResolvedArchivePath
$ArchiveFile = Split-Path -Leaf $ResolvedArchivePath

# Comprehensive Python security scan before executing any Docker containers:
# Enforces: regular files/directories only, no symlinks, no hardlinks, no FIFOs/devices,
# no absolute paths, no drive letters, no '..' traversal, no control characters.
$scanScript = @'
import tarfile, sys

archive_path = sys.argv[1]
try:
    with tarfile.open(archive_path, 'r:*') as t:
        members = t.getmembers()
        names = []
        for m in members:
            # Check links first (symlinks and hardlinks)
            if m.issym() or m.islnk() or m.linkname:
                msg = f"SECURITY ERROR: Member '{m.name}' is a link (linkname='{m.linkname}')"
                print(msg, file=sys.stderr)
                print(msg)
                sys.exit(3)
            # Allow only regular files and directories
            if not (m.isreg() or m.isdir()):
                msg = f"SECURITY ERROR: Member '{m.name}' is not a regular file or directory (type={m.type})"
                print(msg, file=sys.stderr)
                print(msg)
                sys.exit(2)
            if any(c in m.name for c in ('\0', '\r', '\n')):
                msg = f"SECURITY ERROR: Member '{m.name}' contains illegal control characters"
                print(msg, file=sys.stderr)
                print(msg)
                sys.exit(4)
            norm = m.name.replace('\\', '/')
            if norm.startswith('/') or (len(norm) > 1 and norm[1] == ':'):
                msg = f"SECURITY ERROR: Member '{m.name}' contains absolute or drive path"
                print(msg, file=sys.stderr)
                print(msg)
                sys.exit(5)
            if '..' in norm.split('/'):
                msg = f"SECURITY ERROR: Member '{m.name}' contains path traversal '..'"
                print(msg, file=sys.stderr)
                print(msg)
                sys.exit(6)
            names.append(norm)

        has_chroma = any('chroma/chroma.sqlite3' in n for n in names)
        has_registry = any('document_registry.json' in n for n in names)
        if not has_chroma:
            print("WARNING: Archive does not contain 'chroma/chroma.sqlite3'", file=sys.stderr)
        if not has_registry:
            print("WARNING: Archive does not contain 'document_registry.json'", file=sys.stderr)

        print(f"VALIDATED: Archive contains {len(members)} safe entries.")
        sys.exit(0)
except Exception as e:
    msg = f"SECURITY ERROR: Archive validation failed: {e}"
    print(msg, file=sys.stderr)
    print(msg)
    sys.exit(1)
'@

$scanOutput = $scanScript | python - $ResolvedArchivePath 2>&1
if ($LASTEXITCODE -ne 0) {
    throw "SECURITY ERROR: Archive validation failed ($scanOutput). Contains invalid member types, corrupted format, or path traversal. Aborting before touching volume or services."
}
Write-Host "    $scanOutput" -ForegroundColor Green

# 4. Stop running services to ensure target volume is quiescent
Write-Host "[2/6] Stopping containers if running to prevent database corruption..." -ForegroundColor Cyan

if (docker ps -q -f "name=^${BackendContainer}$") {
    $backendWasRunning = $true
    Write-Host "    Stopping $BackendContainer..." -ForegroundColor Gray
    docker stop $BackendContainer | Out-Null
}
if (docker ps -q -f "name=^${FrontendContainer}$") {
    $frontendWasRunning = $true
    Write-Host "    Stopping $FrontendContainer..." -ForegroundColor Gray
    docker stop $FrontendContainer | Out-Null
}

# 5. Create a safety backup of the target volume before touching it
Write-Host "[3/6] Creating safety snapshot of existing volume data before replacement..." -ForegroundColor Cyan
$ResolvedBackupDir = Join-Path $ProjectRoot $BackupDir
if (-not (Test-Path $ResolvedBackupDir)) {
    New-Item -ItemType Directory -Path $ResolvedBackupDir -Force | Out-Null
}

$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$SafetyFilename = "rag_safety_pre_restore_${VolumeName}_${Timestamp}.tar.gz"
$SafetyPath = Join-Path $ResolvedBackupDir $SafetyFilename

# Check if target volume exists
$volCheck = docker volume ls --filter "name=^${VolumeName}$" --format "{{.Name}}"
if ($volCheck -eq $VolumeName) {
    docker run --rm `
        -v "${VolumeName}:/source:ro" `
        -v "${ResolvedBackupDir}:/backup" `
        alpine tar czf "/backup/$SafetyFilename" -C /source . | Out-Null
    Write-Host "    Safety backup created: $SafetyPath" -ForegroundColor Gray
} else {
    Write-Host "    Volume '$VolumeName' does not exist yet; creating it..." -ForegroundColor Cyan
    docker volume create $VolumeName | Out-Null
}

try {
    # 6. Purge volume contents and extract archive
    Write-Host "[4/6] Restoring volume contents from archive..." -ForegroundColor Cyan
    # Clean volume contents without deleting the named volume itself
    docker run --rm `
        -v "${VolumeName}:/target" `
        alpine sh -c "rm -rf /target/* /target/.[!.]*"

    if ($LASTEXITCODE -ne 0) {
        throw "Failed to clean existing volume contents."
    }

    if ($SimulateFailure -eq "extraction" -or $SimulateFailure -eq "rollback") {
        throw "SIMULATED FAILURE: Simulated extraction failure after volume cleared."
    }

    # Extract archive into volume
    docker run --rm `
        -v "${VolumeName}:/target" `
        -v "${ArchiveDir}:/backup:ro" `
        alpine tar xzf "/backup/$ArchiveFile" -C /target --no-same-owner

    if ($LASTEXITCODE -ne 0) {
        throw "Failed to extract archive into volume '$VolumeName'."
    }

    # 7. Set and verify correct non-root permissions for raguser (UID 999, GID 999)
    if ($SimulateFailure -eq "chown") {
        throw "SIMULATED FAILURE: Simulated chown permission restoration failure."
    }

    Write-Host "    Setting volume ownership to non-root user (UID 999, GID 999)..." -ForegroundColor Gray
    docker run --rm `
        -v "${VolumeName}:/target" `
        alpine chown -R 999:999 /target

    if ($LASTEXITCODE -ne 0) {
        throw "Failed to set volume permissions for non-root user (UID 999, GID 999)."
    }

    # Verify ownership
    $ownerResult = docker run --rm `
        -v "${VolumeName}:/target:ro" `
        alpine stat -c "%u:%g" /target

    if ($LASTEXITCODE -ne 0 -or $ownerResult.Trim() -ne "999:999") {
        throw "Volume ownership verification failed. Expected UID:GID 999:999, got: '$($ownerResult.Trim())'."
    }

    # 8. Post-restore integrity verification
    Write-Host "[5/6] Verifying restored volume structure..." -ForegroundColor Cyan
    $verifyResult = docker run --rm `
        -v "${VolumeName}:/target:ro" `
        alpine sh -c "test -f /target/chroma/chroma.sqlite3 && test -f /target/document_registry.json && echo 'OK' || echo 'MISSING'"

    if ($verifyResult.Trim() -ne "OK") {
        throw "Restored volume verification failed. Core files ('chroma.sqlite3' or 'document_registry.json') missing."
    }
    Write-Host "    Restored filesystem verification passed." -ForegroundColor Green

    # Mark restoration as fully successful
    $restoreSucceeded = $true

} catch {
    $restoreError = $_
    Write-Host "`n[RESTORE FAILED] $restoreError" -ForegroundColor Red

    # Automatic Safety Rollback
    if ($SafetyPath -and (Test-Path $SafetyPath)) {
        Write-Host "`n>>> INITIATING AUTOMATIC SAFETY ROLLBACK <<<" -ForegroundColor Yellow
        Write-Host "Restoring original volume state from safety snapshot: $SafetyPath" -ForegroundColor Yellow
        $rollbackAttempted = $true

        try {
            if ($SimulateFailure -eq "rollback") {
                throw "SIMULATED FAILURE: Simulated failure during automatic rollback execution."
            }

            # 1. Clean volume contents
            docker run --rm `
                -v "${VolumeName}:/target" `
                alpine sh -c "rm -rf /target/* /target/.[!.]*"

            # 2. Extract safety archive into volume
            docker run --rm `
                -v "${VolumeName}:/target" `
                -v "${ResolvedBackupDir}:/backup:ro" `
                alpine tar xzf "/backup/$SafetyFilename" -C /target --no-same-owner

            if ($LASTEXITCODE -ne 0) {
                throw "Failed to extract safety backup archive during rollback."
            }

            # 3. Restore ownership
            docker run --rm `
                -v "${VolumeName}:/target" `
                alpine chown -R 999:999 /target

            if ($LASTEXITCODE -ne 0) {
                throw "Failed to restore ownership during rollback."
            }

            # 4. Verify rollback integrity
            $rollbackVerify = docker run --rm `
                -v "${VolumeName}:/target:ro" `
                alpine sh -c "test -f /target/chroma/chroma.sqlite3 && test -f /target/document_registry.json && echo 'OK' || echo 'MISSING'"

            if ($rollbackVerify.Trim() -ne "OK") {
                throw "Rollback verification failed: core files ('chroma.sqlite3' or 'document_registry.json') missing."
            }

            $rollbackSucceeded = $true
            Write-Host ">>> AUTOMATIC ROLLBACK SUCCEEDED <<<" -ForegroundColor Green
            Write-Host "Volume '$VolumeName' has been restored to its pre-restore state." -ForegroundColor Green
        } catch {
            $rollbackError = $_
            Write-Host "`n[FATAL] AUTOMATIC ROLLBACK FAILED: $rollbackError" -ForegroundColor Red
            Write-Host "Volume '$VolumeName' is in an inconsistent state." -ForegroundColor Red
            Write-Host "Manual disaster recovery is required using safety snapshot: $SafetyPath" -ForegroundColor Red
        }
    } else {
        Write-Host "No safety snapshot available for automatic rollback." -ForegroundColor Red
    }

    # Re-throw original error
    if (-not $rollbackSucceeded) {
        throw "Restore failed and automatic rollback was not successful. Original error: $restoreError"
    } else {
        throw "Restore failed ($restoreError). Automatic rollback successfully restored original volume state."
    }

} finally {
    # 9. Restart services ONLY if restore succeeded OR if rollback succeeded
    if ($restoreSucceeded -or $rollbackSucceeded) {
        if (($backendWasRunning -or $frontendWasRunning) -and (-not $NoRestart)) {
            Write-Host "`n[6/6] Restarting services and verifying health..." -ForegroundColor Cyan
            if ($backendWasRunning) {
                docker start $BackendContainer | Out-Null
            }
            if ($frontendWasRunning) {
                docker start $FrontendContainer | Out-Null
            }

            # Wait up to 30s for backend healthcheck
            if ($backendWasRunning) {
                Write-Host "    Waiting for backend service to become healthy..." -ForegroundColor Gray
                $healthy = $false
                for ($i = 0; $i -lt 15; $i++) {
                    Start-Sleep -Seconds 2
                    $healthStatus = docker inspect $BackendContainer --format "{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}" 2>$null
                    if ($healthStatus -eq "healthy" -or $healthStatus -eq "running") {
                        $healthy = $true
                        break
                    }
                }
                if ($healthy) {
                    Write-Host "    Backend healthcheck: HEALTHY" -ForegroundColor Green
                } else {
                    Write-Warning "Backend did not report 'healthy' within 30s. Check logs with 'docker logs $BackendContainer'."
                }
            }
        } else {
            Write-Host "[6/6] Service restart skipped (services were not running or -NoRestart specified)." -ForegroundColor Cyan
        }
    } else {
        # Unrecoverable failed state: DO NOT restart services!
        Write-Host "`n[SAFETY LOCK] Services remain STOPPED because restoration failed and rollback could not be completed." -ForegroundColor Red
        Write-Host "Do NOT start containers until manual recovery is performed from: $SafetyPath" -ForegroundColor Red
    }
}

Write-Host "`n=== RESTORE COMPLETED SUCCESSFULLY ===" -ForegroundColor Green
Write-Host "Target Volume:  $VolumeName"
Write-Host "Source Archive: $ResolvedArchivePath"
Write-Host "Safety Backup:  $SafetyPath"
Write-Host "======================================" -ForegroundColor Green
