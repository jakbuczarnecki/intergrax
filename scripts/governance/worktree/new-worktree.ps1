# Create a git worktree per the igx-worktree skill (Windows-first).
# Layout: <parent-of-main-checkout>/_wt/<repo-name>/<slug>, branch igx/<slug>, base origin/<BaseBranch>.
param(
    [Parameter(Mandatory = $true)]
    [string] $TicketId,
    [string] $BaseBranch = "development",
    [string] $Slug = ""
)

$ErrorActionPreference = "Stop"

# Main checkout root, also when run from inside a worktree.
$common = (git rev-parse --path-format=absolute --git-common-dir).Trim()
$main = Split-Path $common -Parent
$repo = Split-Path $main -Leaf

if (-not $Slug) { $Slug = $TicketId }
$Slug = ($Slug.ToLower() -replace '[^a-z0-9-]', '-').Trim('-')
if ($Slug.Length -gt 24) { $Slug = $Slug.Substring(0, 24).Trim('-') }
if (-not $Slug) { Write-Error "Empty slug; pass -Slug with lowercase [a-z0-9-]." }

$wtBase = Join-Path (Join-Path (Split-Path $main -Parent) "_wt") $repo
$wtPath = Join-Path $wtBase $Slug
$branch = "igx/$Slug"

if (Test-Path $wtPath) { Write-Error "Worktree path already exists: $wtPath" }
New-Item -ItemType Directory -Force -Path $wtBase | Out-Null

# git writes progress to stderr; do not let that stop the script.
$ErrorActionPreference = "Continue"
git -C $main fetch origin $BaseBranch 2>&1 | Out-Null
git -C $main worktree add -b $branch $wtPath "origin/$BaseBranch" 2>&1 | Out-Host
if ($LASTEXITCODE -ne 0) { Write-Error "git worktree add failed (branch $branch may already exist)." }

Write-Host "[INFO] Worktree: $wtPath branch $branch (base origin/$BaseBranch)"
Write-Host "[INFO] Next: cd $wtPath; uv sync; uv run python -m scripts.governance.igx_gov bootstrap"
