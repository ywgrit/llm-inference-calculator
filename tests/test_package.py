def test_package_exposes_version():
    import kvcalc

    assert kvcalc.__version__ == "0.1.0"
