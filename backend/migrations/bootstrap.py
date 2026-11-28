from sqlalchemy import inspect, text

from src.config.database import Base, engine
from src.models import account, audit, dataset, review, run  # noqa: F401


def _add_missing_columns():
    """Additive column upgrades for tables created before a field was introduced."""
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    if 'analysis_runs' in tables:
        columns = {column['name'] for column in inspector.get_columns('analysis_runs')}
        if 'inputs' not in columns:
            with engine.begin() as connection:
                connection.execute(text('ALTER TABLE analysis_runs ADD COLUMN inputs JSON'))


def bootstrap():
    Base.metadata.create_all(engine)
    _add_missing_columns()
