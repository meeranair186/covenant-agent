"""Persistence with SQLAlchemy. SQLite by default; set DATABASE_URL for Postgres."""

from __future__ import annotations

from datetime import UTC, date, datetime

from sqlalchemy import JSON, Date, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from covenant_monitor.config import get_settings
from covenant_monitor.models import Covenant, MonitoringRun


def _now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class AgreementRow(Base):
    __tablename__ = "agreements"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(255))
    filename: Mapped[str] = mapped_column(String(255), default="")
    extraction_method: Mapped[str] = mapped_column(String(16), default="rule")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    covenants: Mapped[list[CovenantRow]] = relationship(
        back_populates="agreement", cascade="all, delete-orphan"
    )
    runs: Mapped[list[RunRow]] = relationship(back_populates="agreement", cascade="all, delete-orphan")


class CovenantRow(Base):
    __tablename__ = "covenants"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    agreement_id: Mapped[int] = mapped_column(ForeignKey("agreements.id"))
    type: Mapped[str] = mapped_column(String(64))
    threshold: Mapped[float] = mapped_column(Float)
    direction: Mapped[str] = mapped_column(String(8))
    unit: Mapped[str] = mapped_column(String(8))
    clause_ref: Mapped[str] = mapped_column(String(64), default="")
    clause_text: Mapped[str] = mapped_column(Text, default="")
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    extracted_by: Mapped[str] = mapped_column(String(8), default="rule")
    agreement: Mapped[AgreementRow] = relationship(back_populates="covenants")

    def to_model(self) -> Covenant:
        return Covenant(
            type=self.type, threshold=self.threshold, direction=self.direction, unit=self.unit,
            clause_ref=self.clause_ref, clause_text=self.clause_text, page=self.page,
            confidence=self.confidence, extracted_by=self.extracted_by,
        )


class RunRow(Base):
    __tablename__ = "runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    agreement_id: Mapped[int] = mapped_column(ForeignKey("agreements.id"))
    as_of: Mapped[date] = mapped_column(Date)
    facility_outstanding: Mapped[float] = mapped_column(Float)
    breaches: Mapped[int] = mapped_column(Integer, default=0)
    near_misses: Mapped[int] = mapped_column(Integer, default=0)
    result: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    agreement: Mapped[AgreementRow] = relationship(back_populates="runs")


_engine = None
_Session: sessionmaker | None = None


def init_db(url: str | None = None) -> sessionmaker:
    global _engine, _Session
    url = url or get_settings().database_url
    kwargs = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {}
    _engine = create_engine(url, **kwargs)
    Base.metadata.create_all(_engine)
    _Session = sessionmaker(bind=_engine, expire_on_commit=False)
    return _Session


def get_session() -> Session:
    if _Session is None:
        init_db()
    return _Session()  # type: ignore[misc]


def save_agreement(s: Session, name: str, filename: str, method: str, covs: list[Covenant]) -> AgreementRow:
    row = AgreementRow(name=name, filename=filename, extraction_method=method)
    row.covenants = [CovenantRow(**c.model_dump(mode="json")) for c in covs]
    s.add(row)
    s.commit()
    return row


def replace_covenants(s: Session, row: AgreementRow, covs: list[Covenant]) -> AgreementRow:
    row.covenants = [CovenantRow(**c.model_dump(mode="json")) for c in covs]
    s.commit()
    return row


def save_run(s: Session, agreement_id: int, run: MonitoringRun) -> RunRow:
    row = RunRow(
        agreement_id=agreement_id,
        as_of=run.as_of,
        facility_outstanding=run.borrowing_base.facility_outstanding,
        breaches=sum(c.status.value == "breach" for c in run.checks),
        near_misses=sum(c.status.value == "near_miss" for c in run.checks),
        result=run.model_dump(mode="json"),
    )
    s.add(row)
    s.commit()
    return row
