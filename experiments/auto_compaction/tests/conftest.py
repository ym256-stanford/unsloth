def pytest_configure(config):
    config.addinivalue_line("markers", "live: needs a running Studio and loaded model (Colab only)")
