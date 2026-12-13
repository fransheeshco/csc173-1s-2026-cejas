from pathlib import Path

from eurominenet_pilot.environment import environment_report


def test_environment_report_is_non_mutating(tmp_path: Path) -> None:
    report = environment_report(tmp_path)
    assert report["storage"]["path"] == str(tmp_path.resolve())
    assert report["storage"]["free_bytes"] > 0
    assert report["storage"]["minimum_recommended_free_bytes"] == 18_378_458_649 * 3
    assert isinstance(report["storage"]["archive_workspace_ready"], bool)
    assert report["archive_download_implemented"] is False
    assert report["archive_download_requires_explicit_approval"] is True
