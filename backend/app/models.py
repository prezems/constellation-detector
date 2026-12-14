"""Tabele stanu ucznia: konto, sesja, zadanie, odkrycie i quiz."""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Wspólna metadana, z której `create_all` tworzy tabele przy starcie."""


class Account(Base):
    """Jedno konto ucznia."""

    __tablename__ = "account"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)

    sessions: Mapped[list[UserSession]] = relationship(
        back_populates="account", cascade="all, delete-orphan"
    )
    tasks: Mapped[list[Task]] = relationship(back_populates="account", cascade="all, delete-orphan")


class UserSession(Base):
    """Jedno wejście na konto."""

    __tablename__ = "user_session"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    account_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("account.id", ondelete="CASCADE"), nullable=False
    )
    idle_expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    account: Mapped[Account] = relationship(back_populates="sessions")


class Task(Base):
    """Jedno przyjęte zdjęcie i jego analiza."""

    __tablename__ = "task"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    account_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("account.id", ondelete="CASCADE"), nullable=False
    )
    state: Mapped[str] = mapped_column(String(16), nullable=False)
    code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    logical_path: Mapped[str] = mapped_column(Text, nullable=False)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    overlay_empty: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    has_image: Mapped[bool] = mapped_column(Boolean, nullable=False)
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    account: Mapped[Account] = relationship(back_populates="tasks")
    figures: Mapped[list[ResultFigure]] = relationship(
        back_populates="task",
        cascade="all, delete-orphan",
        order_by="ResultFigure.position",
    )


class ResultFigure(Base):
    """Jedna figura narysowana na zadaniu."""

    __tablename__ = "result_figure"
    __table_args__ = (UniqueConstraint("task_id", "position"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    task_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("task.id", ondelete="CASCADE"), nullable=False
    )
    identifier: Mapped[str] = mapped_column(Text, nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False)

    task: Mapped[Task] = relationship(back_populates="figures")
    points: Mapped[list[ResultPoint]] = relationship(
        back_populates="figure",
        cascade="all, delete-orphan",
        order_by="ResultPoint.position",
    )


class ResultPoint(Base):
    """Jeden wierzchołek figury w pikselach kadru do rysowania."""

    __tablename__ = "result_point"
    __table_args__ = (UniqueConstraint("figure_id", "position"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    figure_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("result_figure.id", ondelete="CASCADE"), nullable=False
    )
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    x: Mapped[float] = mapped_column(Float, nullable=False)
    y: Mapped[float] = mapped_column(Float, nullable=False)

    figure: Mapped[ResultFigure] = relationship(back_populates="points")
