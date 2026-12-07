import pytest

from taxi_demand.session import configure, get_spark


@pytest.fixture(scope="session")
def spark():
    """テストの実行全体で1つのセッションを使う。"""
    session = configure(get_spark())
    yield session
    session.stop()
