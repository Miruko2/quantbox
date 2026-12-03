"""Static safety contracts for the Windows server-to-local data puller."""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "deploy" / "windows" / "sync_quantbox_data.ps1"
BAT = ROOT / "deploy" / "windows" / "sync_quantbox_data.bat"


def test_sync_wrapper_is_readonly_direction_and_fail_closed():
    text = SCRIPT.read_text(encoding="utf-8")
    assert ".quantbox\\rainyun-deploy.json" in text
    assert '"BatchMode=yes"' in text
    assert '"IdentitiesOnly=yes"' in text
    assert '"StrictHostKeyChecking=yes"' in text
    assert "data-sync freeze" in text
    assert "data-sync discard-freeze" in text
    assert '"data-sync", "prepare-staging"' in text
    assert '"data-sync", "verify-staging"' in text
    assert '"data-sync", "import-staging"' in text
    assert ".partial" in text and "Get-FileHash" in text
    assert "rainyun-public-data" in text
    assert "scp" in text
    assert "scp -r" not in text
    assert "function Invoke-SftpBatch" in text
    assert "Invoke-SftpBatch ((" in text
    assert '$sftpBatchSize = 200' in text and '("-q", "-b", $batchPath)' in text
    assert 'WriteAllLines(' in text
    assert text.index("Invoke-SftpBatch ((") < text.index("Get-FileHash -LiteralPath $record.Partial")
    assert "$diagnostic = & sftp @Arguments 2>&1" in text
    assert '$diagnostic | ForEach-Object { Write-Host $_ }' in text
    assert "paper_account" not in text
    assert "okx_demo" not in text
    assert "api_key" not in text.lower()


def test_sync_wrapper_only_discards_its_marked_remote_freeze():
    text = SCRIPT.read_text(encoding="utf-8")
    remote_deletes = [line.strip() for line in text.splitlines() if '"rm ' in line]
    assert remote_deletes == []
    assert "Remove-Item -Recurse" not in text
    assert '$remoteData = $remoteFreeze' in text
    assert 'if ($freezeCreated)' in text
    assert "data-sync discard-freeze --output-root $remoteFreeze" in text


def test_sync_wrapper_batches_small_files_without_weakening_atomicity():
    text = SCRIPT.read_text(encoding="utf-8")
    assert 'sftp_batch_${commit}_${batchStart}.txt' in text
    assert '$commands.Add("cd $remoteData")' in text
    assert '$commands.Add("get `"$relative`" `"$sftpLocal`"")' in text
    assert '"$localFile.partial"' in text
    assert "Get-FileHash -LiteralPath $record.Partial -Algorithm SHA256" in text
    assert "Move-Item -LiteralPath $record.Partial -Destination $record.LocalFile -Force" in text
    assert text.index("Get-FileHash -LiteralPath $record.Partial") < text.index(
        "Move-Item -LiteralPath $record.Partial"
    )
    assert "Remove-Item -Recurse" not in text


def test_sync_batch_calls_only_the_powershell_wrapper():
    text = BAT.read_text(encoding="utf-8").lower()
    assert "sync_quantbox_data.ps1" in text
    assert "ssh " not in text and "scp " not in text


def test_sync_wrapper_runs_local_module_from_repo_root_and_restores_location():
    text = SCRIPT.read_text(encoding="utf-8")
    push_index = text.index("Push-Location -LiteralPath $repo")
    prepare_index = text.index('"data-sync", "prepare-staging"')
    pop_index = text.index("Pop-Location")
    assert push_index < prepare_index < pop_index
    assert text.count("Push-Location") == 1
    assert text.count("Pop-Location") == 1
