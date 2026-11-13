<#
.SYNOPSIS
    Creates a consistent, timestamped backup archive of a Docker named volume.

.DESCRIPTION
    Safely archives the contents of the Enterprise RAG Docker volume (ChromaDB vectors,
    registry metadata, and raw PDF files) to a compressed tar.gz archive outside Docker storage.
    If the backend container is running, it is gracefully stopped to ensure SQLite and HNSW
    index consistency, and restarted after archiving completes.

.PARAMETER VolumeName
    Name of the Docker volume to back up. Default: "enterprise_rag_data".

.PARAMETER BackupDir
    Host directory where backup archives are stored. Default: "backups".

.PARAMETER ContainerName
    Name of the backend container to pause for data consistency. Default: "enterprise_rag_backend".

.PARAMETER NoRestart
    Switch to prevent restarting the backend container after backup completion.

.EXAMPLE
    .\scripts\backup_volume.ps1
    .\scripts\backup_volume.ps1 -VolumeName "enterprise_rag_data" -BackupDir "C:\backups"
#>

[CmdletBinding()]
param(
    [string]$VolumeName = "enterprise_rag_data",
    [string]$BackupDir = "backups",
    [string]$ContainerName = "enterprise_rag_backend",
    [switch]$NoRestart
)

$ErrorActionPreference = "Stop"

# 1. Resolve project root and backup directory
$ProjectRoot = (Get-Item $PSScriptRoot).Parent.FullName
if (-not [System.IO.Path]::IsPathRooted($BackupDir)) {
    $ResolvedBackupDir = Join-Path $ProjectRoot $BackupDir
} else {
    $ResolvedBackupDir = $BackupDir
}

if (-not (Test-Path $ResolvedBackupDir)) {
    New-Item -ItemType Directory -Path $ResolvedBackupDir -Force | Out-Null
}

# 2. Verify volume exists
$volumeCheck = docker volume ls --filter "name=^${VolumeName}$" --format "{{.Name}}"
if ($volumeCheck -ne $VolumeName) {
    throw "Target Docker volume '$VolumeName' does not exist."
}

# 3. Prevent silent overwriting
$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$ArchiveFilename = "rag_backup_${VolumeName}_${Timestamp}.tar.gz"
$ArchivePath = Join-Path $ResolvedBackupDir $ArchiveFilename

if (Test-Path $ArchivePath) {
    throw "Backup archive '$ArchivePath' already exists. Aborting to prevent silent overwrite."
}

# 4. Check container state & establish SQLite / index consistency
$wasRunning = $false
$runningCheck = docker ps -q -f "name=^${ContainerName}$"
if ($runningCheck) {
    $wasRunning = $true
    Write-Host "[1/4] Gracefully stopping '$ContainerName' to flush SQLite transactions and ensure consistent snapshot..." -ForegroundColor Cyan
    docker stop $ContainerName | Out-Null
} else {
    Write-Host "[1/4] Container '$ContainerName' is not running. Volume is quiescent..." -ForegroundColor Cyan
}

try {
    # 5. Archive volume contents using an isolated Alpine helper container (read-only source mount)
    Write-Host "[2/4] Archiving volume '$VolumeName' to '$ArchiveFilename'..." -ForegroundColor Cyan

    $dockerBackupMount = $ResolvedBackupDir -replace '\\', '/'

    docker run --rm `
        -v "${VolumeName}:/source:ro" `
        -v "${ResolvedBackupDir}:/backup" `
        alpine tar czf "/backup/$ArchiveFilename" -C /source .

    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create archive from volume '$VolumeName'."
    }

    # 6. Verify archive integrity and check essential contents
    Write-Host "[3/4] Verifying archive integrity and structure..." -ForegroundColor Cyan
    $testOutput = docker run --rm `
        -v "${ResolvedBackupDir}:/backup:ro" `
        alpine tar tzf "/backup/$ArchiveFilename"

    if ($LASTEXITCODE -ne 0) {
        throw "Archive integrity check failed. The archive may be corrupted."
    }

    $hasChroma = $testOutput | Select-String "chroma/chroma.sqlite3"
    $hasRegistry = $testOutput | Select-String "document_registry.json"

    if (-not $hasChroma) {
        Write-Warning "Archive does not contain 'chroma/chroma.sqlite3'."
    }
    if (-not $hasRegistry) {
        Write-Warning "Archive does not contain 'document_registry.json'."
    }

} finally {
    # 7. Restart container if it was running before backup
    if ($wasRunning -and (-not $NoRestart)) {
        Write-Host "[4/4] Restarting '$ContainerName'..." -ForegroundColor Cyan
        docker start $ContainerName | Out-Null
    }
}

# 8. Report results
$FileInfo = Get-Item $ArchivePath
$Sha256 = (Get-FileHash -Path $ArchivePath -Algorithm SHA256).Hash
$SizeMB = [math]::Round($FileInfo.Length / 1MB, 2)
$SizeKB = [math]::Round($FileInfo.Length / 1KB, 2)

Write-Host "`n=== BACKUP COMPLETED SUCCESSFULLY ===" -ForegroundColor Green
Write-Host "Archive File: $ArchivePath"
Write-Host "File Size:    $SizeMB MB ($SizeKB KB / $($FileInfo.Length) bytes)"
Write-Host "SHA256:       $Sha256"
Write-Host "Volume Name:  $VolumeName"
Write-Host "Timestamp:    $Timestamp"
Write-Host "=====================================" -ForegroundColor Green
