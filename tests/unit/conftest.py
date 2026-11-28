import pytest


@pytest.fixture(scope="session")
def spark():
    pyspark = pytest.importorskip("pyspark")  # noqa: F841 - se omite si no hay pyspark/Java
    from pyspark.sql import SparkSession

    try:
        session = SparkSession.builder.master("local[1]").appName("unit-tests").getOrCreate()
    except Exception as exc:  # p.ej. sin Java en la máquina local
        pytest.skip(f"Spark local no disponible: {exc}")
    yield session
    session.stop()
