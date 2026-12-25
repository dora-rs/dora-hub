import pytest


def test_import_main():
    from dora_mujoco_husky.main import main

    # Check that everything is working, and catch dora Runtime Exception as we're not running in a dora dataflow.
    with pytest.raises(RuntimeError):
        main()


def test_husky_model_resource():
    from importlib.resources import files

    assert files("dora_mujoco_husky").joinpath("husky", "husky.xml").is_file()
