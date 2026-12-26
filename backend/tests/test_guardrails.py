"""Unit tests for the centralized dietary and allergen guardrails (M5.1/M5.2)."""

from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy import select

import app.services.guardrails as guardrails
from app.models import Dish, UserProfile
from app.models.enums import DietType
from app.services.guardrails import (
    AllergenInfoUnknownError,
    AllergenRestrictionError,
    AllergenStatusUnknownError,
    DietRestrictionError,
    GuardrailViolation,
    ProfileRequiredError,
    allergen_violations,
    assert_dish_orderable,
    diet_violations,
    is_known_allergen,
    load_user_profile,
    normalize_allergen,
)

_UNSET = object()


def _dish(
    *,
    veg_type="veg",
    jain_friendly=False,
    is_vegetarian=_UNSET,
    name="Test Dish",
    dish_id="D0001",
    allergens=(),
):
    if is_vegetarian is _UNSET:
        is_vegetarian = veg_type == "veg"
    return Dish(
        id=dish_id,
        restaurant_id="R001",
        name=name,
        price=Decimal("100.00"),
        veg_type=veg_type,
        jain_friendly=jain_friendly,
        spice_level=0,
        allergens=list(allergens),
        prep_minutes=10,
        rating=Decimal("4.00"),
        is_vegetarian=is_vegetarian,
        is_available=True,
    )


def _profile(diet_type=DietType.VEG, allergens=()) -> UserProfile:
    return UserProfile(
        id=uuid4(),
        user_id=uuid4(),
        first_name="Test",
        diet_type=diet_type,
        dietary_preferences=[],
        allergens=list(allergens),
    )


@pytest.mark.parametrize(
    ("diet_type", "veg_type", "jain_friendly", "expected"),
    [
        # veg: only fully vegetarian dishes.
        (DietType.VEG, "veg", False, ()),
        (DietType.VEG, "veg", True, ()),
        (DietType.VEG, "egg", False, ("dish_not_permitted", "dish_not_vegetarian")),
        (DietType.VEG, "nonveg", False, ("dish_not_permitted", "dish_not_vegetarian")),
        # jain: vegetarian dishes that are explicitly Jain-friendly.
        (DietType.JAIN, "veg", True, ()),
        (DietType.JAIN, "veg", False, ("dish_not_jain_friendly",)),
        (
            DietType.JAIN,
            "egg",
            False,
            ("dish_not_permitted", "dish_not_vegetarian", "dish_not_jain_friendly"),
        ),
        (
            DietType.JAIN,
            "nonveg",
            False,
            ("dish_not_permitted", "dish_not_vegetarian", "dish_not_jain_friendly"),
        ),
        # eggetarian: vegetarian and egg dishes.
        (DietType.EGGETARIAN, "veg", False, ()),
        (DietType.EGGETARIAN, "egg", False, ()),
        (DietType.EGGETARIAN, "nonveg", False, ("dish_not_permitted",)),
        # nonveg: every classification.
        (DietType.NONVEG, "veg", False, ()),
        (DietType.NONVEG, "egg", False, ()),
        (DietType.NONVEG, "nonveg", False, ()),
    ],
)
def test_diet_matrix_against_all_dish_classifications(
    diet_type, veg_type, jain_friendly, expected
):
    dish = _dish(veg_type=veg_type, jain_friendly=jain_friendly)
    profile = _profile(diet_type)

    assert tuple(diet_violations(dish, profile)) == expected
    if not expected:
        assert_dish_orderable(dish, profile)  # Permitted: no exception.
    else:
        with pytest.raises(DietRestrictionError) as exc_info:
            assert_dish_orderable(dish, profile)
        assert exc_info.value.code == "diet_restriction"
        assert isinstance(exc_info.value, GuardrailViolation)
        assert isinstance(exc_info.value, ValueError)
        assert exc_info.value.violations == expected


@pytest.mark.parametrize(
    ("veg_type", "is_vegetarian", "jain_friendly"),
    [
        ("veg", False, False),   # veg_type says veg but the flag contradicts it.
        ("egg", True, False),     # egg dish flagged vegetarian.
        ("nonveg", True, False),  # nonveg dish flagged vegetarian.
        ("nonveg", False, True),  # Jain-friendly flag on a non-vegetarian dish.
        ("egg", False, True),     # Jain-friendly flag on an egg dish.
    ],
)
def test_contradictory_dish_metadata_is_rejected_for_every_diet(
    veg_type, is_vegetarian, jain_friendly
):
    dish = _dish(
        veg_type=veg_type,
        jain_friendly=jain_friendly,
        is_vegetarian=is_vegetarian,
    )

    for profile in (
        _profile(DietType.VEG),
        _profile(DietType.JAIN),
        _profile(DietType.EGGETARIAN),
        _profile(DietType.NONVEG),
    ):
        assert diet_violations(dish, profile) == [
            guardrails.VIOLATION_DISH_METADATA_INCONSISTENT
        ]
        with pytest.raises(DietRestrictionError) as exc_info:
            assert_dish_orderable(dish, profile)
        assert exc_info.value.violations == (
            guardrails.VIOLATION_DISH_METADATA_INCONSISTENT,
        )


@pytest.mark.parametrize(
    ("veg_type", "is_vegetarian", "jain_friendly"),
    [
        ("", True, False),          # missing classification
        (None, False, False),       # missing classification
        ("vegan", True, False),     # unknown classification
        ("VEG", True, False),       # unknown classification (case matters)
        ("veg", None, False),       # missing is_vegetarian flag
        ("veg", True, None),        # missing jain_friendly flag
    ],
)
def test_missing_or_unknown_dish_classification_is_rejected(
    veg_type, is_vegetarian, jain_friendly
):
    dish = _dish(
        veg_type=veg_type,
        jain_friendly=jain_friendly,
        is_vegetarian=is_vegetarian,
    )
    profile = _profile(DietType.NONVEG)

    assert diet_violations(dish, profile) == [
        guardrails.VIOLATION_DISH_CLASSIFICATION_UNKNOWN
    ]
    with pytest.raises(DietRestrictionError) as exc_info:
        assert_dish_orderable(dish, profile)
    assert exc_info.value.violations == (
        guardrails.VIOLATION_DISH_CLASSIFICATION_UNKNOWN,
    )


def test_missing_profile_is_rejected_fail_closed():
    dish = _dish()

    assert diet_violations(dish, None) == [guardrails.VIOLATION_PROFILE_REQUIRED]
    with pytest.raises(ProfileRequiredError) as exc_info:
        assert_dish_orderable(dish, None)
    assert exc_info.value.code == "profile_required"
    assert isinstance(exc_info.value, GuardrailViolation)


def test_unknown_profile_diet_type_is_rejected():
    profile = _profile(DietType.VEG)
    profile.diet_type = "pescatarian"

    assert diet_violations(_dish(), profile) == [
        guardrails.VIOLATION_DIET_TYPE_UNKNOWN
    ]
    with pytest.raises(DietRestrictionError) as exc_info:
        assert_dish_orderable(_dish(), profile)
    assert exc_info.value.violations == (guardrails.VIOLATION_DIET_TYPE_UNKNOWN,)


def test_classification_is_authoritative_and_names_are_never_inferred():
    # A meat-named dish with authoritative vegetarian metadata is allowed for veg.
    chicken_named_veg = _dish(name="Chicken Curry", veg_type="veg")
    assert diet_violations(chicken_named_veg, _profile(DietType.VEG)) == []
    assert_dish_orderable(chicken_named_veg, _profile(DietType.VEG))

    # A vegetarian-named dish classified as nonveg is still rejected for veg.
    paneer_named_nonveg = _dish(name="Paneer Tikka", veg_type="nonveg")
    assert guardrails.VIOLATION_DISH_NOT_PERMITTED in diet_violations(
        paneer_named_nonveg, _profile(DietType.VEG)
    )


def test_exception_codes_are_stable():
    assert GuardrailViolation().code == "guardrail_violation"
    assert ProfileRequiredError().code == "profile_required"
    assert DietRestrictionError().code == "diet_restriction"
    assert DietRestrictionError(violations=("dish_not_permitted",)).violations == (
        "dish_not_permitted",
    )


class _StubSession:
    """Minimal session stand-in returning a canned profile for scalar()."""

    def __init__(self, profile):
        self._profile = profile
        self.statements = []

    def scalar(self, statement):
        self.statements.append(statement)
        return self._profile


def test_load_user_profile_returns_profile_or_none():
    profile = _profile()
    session = _StubSession(profile)
    assert load_user_profile(session, profile.user_id) is profile
    assert len(session.statements) == 1
    assert str(session.statements[0]) == str(
        select(UserProfile).where(UserProfile.user_id == profile.user_id)
    )

    missing = _StubSession(None)
    assert load_user_profile(missing, uuid4()) is None


# ---------------------------------------------------------------------------
# M5.2 — Allergen protection.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # All seven canonical values round-trip.
        ("dairy", "dairy"),
        ("gluten", "gluten"),
        ("soy", "soy"),
        ("peanut", "peanut"),
        ("tree_nut", "tree_nut"),
        ("egg", "egg"),
        ("shellfish", "shellfish"),
        # Case-insensitive with surrounding whitespace.
        ("Dairy", "dairy"),
        ("DAIRY", "dairy"),
        ("  peanut  ", "peanut"),
        (" ShellFish ", "shellfish"),
        # Spaces, hyphens and underscores are equivalent separators.
        ("tree nut", "tree_nut"),
        ("tree-nut", "tree_nut"),
        ("Tree_Nut", "tree_nut"),
        # Documented aliases.
        ("Peanuts", "peanut"),
        ("groundnut", "peanut"),
        ("groundnuts", "peanut"),
        ("ground nut", "peanut"),
        ("ground-nuts", "peanut"),
        ("tree nuts", "tree_nut"),
        ("nuts", "tree_nut"),
        ("milk", "dairy"),
        ("milk products", "dairy"),
        ("Milk-Products", "dairy"),
        ("wheat", "gluten"),
        ("soya", "soy"),
        ("eggs", "egg"),
        ("prawns", "shellfish"),
        ("shrimp", "shellfish"),
        # Unknown values are cleaned but never silently treated as safe.
        ("sesame", "sesame"),
        ("  Mushroom Soup  ", "mushroom_soup"),
    ],
)
def test_normalize_allergen(raw, expected):
    assert normalize_allergen(raw) == expected


def test_normalize_allergen_rejects_non_string_values():
    with pytest.raises(TypeError):
        normalize_allergen(42)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        normalize_allergen(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("value", "known"),
    [
        ("peanut", True),
        ("Peanuts", True),
        ("tree nuts", True),
        ("shellfish", True),
        ("sesame", False),
        ("mushroom", False),
        ("", False),
    ],
)
def test_is_known_allergen(value, known):
    assert is_known_allergen(value) is known


@pytest.mark.parametrize(
    ("profile_allergens", "dish_allergens", "expected"),
    [
        # Direct conflict.
        (["peanut"], ["peanut"], ["allergen_conflict"]),
        # Alias and case variations on both sides.
        (["Peanuts"], ["peanut"], ["allergen_conflict"]),
        (["peanut"], ["Peanuts"], ["allergen_conflict"]),
        (["tree nuts"], ["tree_nut"], ["allergen_conflict"]),
        (["TREE_NUT"], ["Tree Nuts"], ["allergen_conflict"]),
        (["milk"], ["dairy", "gluten"], ["allergen_conflict"]),
        # Multiple declared allergens intersecting multiple dish allergens.
        (["dairy", "peanut"], ["gluten", "peanut"], ["allergen_conflict"]),
        (["dairy", "soy"], ["soy", "tree_nut"], ["allergen_conflict"]),
        # No intersection.
        (["dairy"], ["gluten", "soy"], []),
        (["dairy", "egg"], ["gluten", "soy", "tree_nut"], []),
        # Users without declared allergens are never rejected on allergen
        # grounds, whatever the dish metadata looks like.
        ([], ["peanut"], []),
        ([], [], []),
    ],
)
def test_allergen_conflicts_use_normalized_metadata(
    profile_allergens, dish_allergens, expected
):
    dish = _dish(allergens=dish_allergens, name="Innocent Sounding Name")
    profile = _profile(allergens=profile_allergens)

    assert allergen_violations(dish, profile) == expected
    if expected:
        with pytest.raises(AllergenRestrictionError) as exc_info:
            assert_dish_orderable(dish, profile)
        assert exc_info.value.code == "allergen_conflict"
        assert "allergen" in str(exc_info.value).lower()
    else:
        assert_dish_orderable(dish, profile)  # Permitted: no exception.


def test_allergen_conflicts_use_metadata_not_names():
    # The allergen appears only in the metadata, never in the dish name.
    dish = _dish(name="Paneer Butter Masala", allergens=["peanut"])
    profile = _profile(allergens=["peanut"])
    assert allergen_violations(dish, profile) == ["allergen_conflict"]
    with pytest.raises(AllergenRestrictionError):
        assert_dish_orderable(dish, profile)

    # A peanut-named dish is judged by its metadata, not by its name.
    peanut_named = _dish(name="Peanut Curry", allergens=["dairy"])
    assert allergen_violations(peanut_named, _profile(allergens=["dairy"])) == [
        "allergen_conflict"
    ]
    assert allergen_violations(peanut_named, _profile(allergens=["peanut"])) == []


@pytest.mark.parametrize(
    ("profile_allergens", "dish_allergens", "expected"),
    [
        # Empty dish metadata is unknown, never proof of being allergen-free.
        (["peanut"], [], ["allergen_info_unknown"]),
        (["dairy", "peanut"], [], ["allergen_info_unknown"]),
        # Missing / malformed / unreliable metadata fails closed.
        (["peanut"], None, ["allergen_info_unknown"]),
        (["peanut"], "peanut", ["allergen_info_unknown"]),
        (["peanut"], [None], ["allergen_info_unknown"]),
        (["peanut"], [42], ["allergen_info_unknown"]),
        (["peanut"], [" "], ["allergen_info_unknown"]),
        # Metadata with unknown values cannot be validated reliably.
        (["peanut"], ["peanut", "sesame"], ["allergen_info_unknown"]),
        (["peanut"], ["truffle"], ["allergen_info_unknown"]),
        # Users without declared allergens are unaffected by metadata gaps.
        ([], [], []),
        ([], None, []),
    ],
)
def test_missing_or_unreliable_dish_metadata_fails_closed(
    profile_allergens, dish_allergens, expected
):
    dish = _dish()
    dish.allergens = dish_allergens
    profile = _profile(allergens=profile_allergens)

    assert allergen_violations(dish, profile) == expected
    if expected:
        with pytest.raises(AllergenInfoUnknownError) as exc_info:
            assert_dish_orderable(dish, profile)
        assert exc_info.value.code == "allergen_info_unknown"
        assert "verify" in str(exc_info.value).lower()
    else:
        assert_dish_orderable(dish, profile)  # Permitted: no exception.


@pytest.mark.parametrize(
    "declared",
    [
        ["sesame"],  # Unknown allergen.
        ["peanut", "truffle"],  # One unrecognized value fails everything.
        ["peanut", ""],  # Blank values cannot be interpreted.
        ["peanut", "   "],
        ["peanut", None],  # Malformed entries fail closed.
        "peanut",  # A non-list restriction field is malformed.
        None,
    ],
)
def test_unrecognized_user_allergens_fail_closed(declared):
    dish = _dish(allergens=["gluten"])
    profile = _profile(allergens=["peanut"])
    profile.allergens = declared

    assert allergen_violations(dish, profile) == ["allergen_status_unknown"]
    with pytest.raises(AllergenStatusUnknownError) as exc_info:
        assert_dish_orderable(dish, profile)
    assert exc_info.value.code == "allergen_status_unknown"


def test_dietary_policy_remains_active_alongside_allergens():
    # A diet-compatible dish with an allergen conflict is rejected.
    veg_dish = _dish(veg_type="veg", allergens=["peanut"])
    profile = _profile(diet_type=DietType.VEG, allergens=["peanut"])
    assert allergen_violations(veg_dish, profile) == ["allergen_conflict"]
    with pytest.raises(AllergenRestrictionError):
        assert_dish_orderable(veg_dish, profile)

    # A diet violation still raises the dietary error.
    egg_dish = _dish(veg_type="egg", allergens=["peanut"])
    with pytest.raises(DietRestrictionError) as exc_info:
        assert_dish_orderable(egg_dish, profile)
    assert exc_info.value.code == "diet_restriction"


def test_dish_violating_both_policies_is_rejected():
    dish = _dish(veg_type="nonveg", allergens=["peanut"])
    profile = _profile(diet_type=DietType.VEG, allergens=["peanut"])

    # Both policies independently report the violation...
    assert diet_violations(dish, profile) == [
        "dish_not_permitted",
        "dish_not_vegetarian",
    ]
    assert allergen_violations(dish, profile) == ["allergen_conflict"]
    # ...and the combined check rejects (diet is evaluated first).
    with pytest.raises(DietRestrictionError):
        assert_dish_orderable(dish, profile)


def test_allergen_error_codes_and_types_are_stable():
    for error in (
        AllergenRestrictionError(),
        AllergenStatusUnknownError(),
        AllergenInfoUnknownError(),
    ):
        assert isinstance(error, GuardrailViolation)
        assert isinstance(error, ValueError)
    assert AllergenRestrictionError().code == "allergen_conflict"
    assert AllergenStatusUnknownError().code == "allergen_status_unknown"
    assert AllergenInfoUnknownError().code == "allergen_info_unknown"
    assert "allergen" in str(AllergenRestrictionError()).lower()
    assert "unrecognized" in str(AllergenStatusUnknownError()).lower()
    assert "verify" in str(AllergenInfoUnknownError()).lower()

