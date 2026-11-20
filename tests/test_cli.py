from src.utils.cli import get_parser, save_run_config


def test_save_run_config_writes_all_args(tmp_path):
    """config.txt round-trips every effective CLI value for the run."""
    args = get_parser().parse_args(["--scenario", "impact", "--N", "64", "--L", "2.0"])

    path = save_run_config(str(tmp_path), args)

    assert path == str(tmp_path / "config.txt")
    lines = (tmp_path / "config.txt").read_text().splitlines()
    written = dict(line.split(" = ", 1) for line in lines)
    assert written["scenario"] == "impact"
    assert written["N"] == "64"
    assert written["L"] == "2.0"
    assert set(written) == set(vars(args))
