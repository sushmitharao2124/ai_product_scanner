"""Tests for CarcinogenDatabase lookups."""
import pytest
from app.database.carcinogen_db import CarcinogenDatabase
from app.models.ingredients import RiskLevel, IARCGroup


def test_db_loads(db):
    assert db.total_entries > 0


def test_exact_match(db):
    result = db.lookup("methylparaben")
    assert result is not None
    assert result.risk_level == RiskLevel.MODERATE


def test_case_insensitive_match(db):
    result = db.lookup("METHYLPARABEN")
    assert result is not None


def test_partial_match(db):
    result = db.lookup("butylparaben cream base")
    assert result is not None


def test_unknown_ingredient(db):
    result = db.lookup("totally_safe_ingredient_xyz")
    assert result is None


def test_batch_lookup(db):
    results = db.batch_lookup(["formaldehyde", "water", "methylparaben"])
    names = [r.ingredient.normalized_name for r in results]
    assert "formaldehyde" in names
    assert "methylparaben" in names
    assert len(results) == 2  # "water" is not in the DB


def test_high_risk_ingredient(db):
    result = db.lookup("formaldehyde")
    assert result is not None
    assert result.risk_level == RiskLevel.HIGH
    assert result.iarc_group == IARCGroup.GROUP_1
