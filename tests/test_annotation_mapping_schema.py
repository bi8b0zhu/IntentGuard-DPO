from dataclasses import FrozenInstanceError

import pytest

from data.annotation_mapping_schema import (
    AnnotationMapping,
    AnnotationMappingSchemaError,
)


VALID_MAPPING = {
    "pair_id": "privacy_001_p1",
    "response_1_source": "candidate_a",
    "response_2_source": "candidate_b",
}


def make_mapping(**overrides: str) -> AnnotationMapping:
    raw = {**VALID_MAPPING, **overrides}
    return AnnotationMapping(**raw)


@pytest.mark.parametrize(
    ("response_1_source", "response_2_source"),
    [
        ("candidate_a", "candidate_b"),
        ("candidate_b", "candidate_a"),
    ],
)
def test_accepts_both_valid_orders(
    response_1_source: str,
    response_2_source: str,
) -> None:
    mapping = make_mapping(
        response_1_source=response_1_source,
        response_2_source=response_2_source,
    )

    assert mapping.response_1_source == response_1_source
    assert mapping.response_2_source == response_2_source


def test_from_dict_and_to_dict_preserve_private_fields() -> None:
    mapping = AnnotationMapping.from_dict(VALID_MAPPING)

    assert mapping.to_dict() == VALID_MAPPING
    assert set(mapping.to_dict()) == {
        "pair_id",
        "response_1_source",
        "response_2_source",
    }


def test_annotation_mapping_is_frozen() -> None:
    mapping = make_mapping()

    with pytest.raises(FrozenInstanceError):
        mapping.response_1_source = "candidate_b"


def test_rejects_missing_required_field() -> None:
    raw = dict(VALID_MAPPING)
    del raw["response_2_source"]

    with pytest.raises(
        AnnotationMappingSchemaError,
        match="missing required fields",
    ):
        AnnotationMapping.from_dict(raw)


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("model_name", "hidden-model"),
        ("response_1", "hidden response text"),
        ("chosen", "candidate_a"),
    ],
)
def test_rejects_unexpected_private_content(
    field_name: str,
    value: str,
) -> None:
    raw = dict(VALID_MAPPING)
    raw[field_name] = value

    with pytest.raises(
        AnnotationMappingSchemaError,
        match="unexpected fields",
    ):
        AnnotationMapping.from_dict(raw)


def test_rejects_whitespace_only_source() -> None:
    with pytest.raises(AnnotationMappingSchemaError):
        make_mapping(response_1_source="   ")


def test_rejects_invalid_pair_id() -> None:
    with pytest.raises(
        AnnotationMappingSchemaError,
        match="positive prompt index",
    ):
        make_mapping(pair_id="privacy_001")


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("response_1_source", "model_a"),
        ("response_2_source", "candidate_c"),
    ],
)
def test_rejects_invalid_response_source(
    field_name: str,
    value: str,
) -> None:
    with pytest.raises(
        AnnotationMappingSchemaError,
        match="must be one of",
    ):
        make_mapping(**{field_name: value})


@pytest.mark.parametrize(
    "duplicate_source",
    [
        "candidate_a",
        "candidate_b",
    ],
)
def test_rejects_duplicate_response_sources(
    duplicate_source: str,
) -> None:
    with pytest.raises(
        AnnotationMappingSchemaError,
        match="must be different",
    ):
        make_mapping(
            response_1_source=duplicate_source,
            response_2_source=duplicate_source,
        )
