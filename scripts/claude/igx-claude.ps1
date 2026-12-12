# © Artur Czarnecki. All rights reserved.
# Start a Claude Code CLI session with a token-economy launch profile (T-IGX-103-A).
# Session-scoped only: --model, --effort, --settings, --mcp-config, --append-system-prompt-file.
# No global settings, permission modes, hooks or project files are changed.
param(
    [ValidateSet("orchestration", "implementation", "research", "review")]
    [string]$Profile = "implementation",
    [ValidateSet("standard", "high")]
    [string]$Risk = "standard",
    [string]$McpConfig = "",
    [switch]$NoTokenHooks,
    [switch]$DryRun,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ClaudeArgs = @()
)
$ErrorActionPreference = "Stop"
$root = (& git rev-parse --show-toplevel)
if ($LASTEXITCODE -ne 0 -or -not $root) { throw "Run inside an Intergrax checkout or worktree." }
$root = $root.Trim()
if (-not (Test-Path (Join-Path $root ".claude/settings.json"))) { throw "Intergrax project settings not found." }
$profiles = Join-Path $PSScriptRoot "profiles"

$table = @{
    orchestration  = @{ model = "opus";   effort = "medium" }
    implementation = @{ model = "sonnet"; effort = "medium" }
    research       = @{ model = "haiku";  effort = "low" }
    review         = @{ model = "sonnet"; effort = "medium" }
}
$model = $table[$Profile].model
$effort = $table[$Profile].effort
if ($Risk -eq "high" -and $Profile -in @("orchestration", "review")) { $model = "opus"; $effort = "high" }

$mcp = if ($McpConfig) { $McpConfig } else { Join-Path $profiles "mcp-empty.json" }
if (-not (Test-Path $mcp)) { throw "MCP configuration missing: $mcp" }
$mcp = (Resolve-Path $mcp).Path

$argv = @("--model", $model, "--effort", $effort, "--strict-mcp-config", "--mcp-config", $mcp)
if (-not $NoTokenHooks) { $argv += @("--settings", (Join-Path $profiles "token-economy.settings.json")) }
if ($Profile -eq "orchestration") { $argv += @("--append-system-prompt-file", (Join-Path $profiles "routing.md")) }
$argv += $ClaudeArgs

if ($DryRun) { Write-Output ("claude " + ($argv -join " ")); exit 0 }
Push-Location $root
try {
    & claude @argv
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $code
