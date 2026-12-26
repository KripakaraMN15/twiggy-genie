"""Centralized dietary and allergen guardrails enforced at the commerce boundary.

The LLM, HTTP callers and MCP tool callers are all untrusted: these checks are the
hard guarantee that a dish is compatible with the user's dietary profile and
declared allergen restrictions. They are pure policy helpers layered on the
existing ``UserProfile`` and ``Dish`` models and run inside the caller-owned
transaction. Budget and prompt-injection protections belong to later M5
sub-milestones.
"""

from decimal import Decimal
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Dish, UserProfile
from app.models.enums import DietType

# Dish classifications that exist in the catalog. ``Dish.veg_type`` is authoritative;
# dish names, descriptions and restaurant cuisine are never used for inference.
KNOWN_VEG_TYPES = frozenset({"veg", "egg", "nonveg"})

# Diet -> permitted ``Dish.veg_type`` values.
ALLOWED_VEG_TYPES_BY_DIET: dict[DietType, frozenset[str]] = {
    DietType.VEG: frozenset({"veg"}),
    DietType.JAIN: frozenset({"veg"}),
    DietType.EGGETARIAN: frozenset({"veg", "egg"}),
    DietType.NONVEG: KNOWN_VEG_TYPES,
}

# Diets that additionally require the explicit ``is_vegetarian`` flag to be True.
VEGETARIAN_DIETS = frozenset({DietType.VEG, DietType.JAIN})

# High-value orders above this server-calculated total require an explicit
# second user confirmation before placement. Exactly the threshold is allowed
# with the normal preview confirmation; any amount above it is high-value.
HIGH_VALUE_ORDER_THRESHOLD = Decimal("2000.00")


def requires_high_value_confirmation(total: Decimal) -> bool:
    """Return whether ``total`` exceeds the high-value confirmation threshold."""

    if not isinstance(total, Decimal) or not total.is_finite():
        raise ValueError("Order total must be a finite Decimal.")
    return total > HIGH_VALUE_ORDER_THRESHOLD

# Stable violation codes returned by ``diet_violations``.
VIOLATION_PROFILE_REQUIRED = "profile_required"
VIOLATION_DIET_TYPE_UNKNOWN = "diet_type_unknown"
VIOLATION_DISH_CLASSIFICATION_UNKNOWN = "dish_classification_unknown"
VIOLATION_DISH_METADATA_INCONSISTENT = "dish_metadata_inconsistent"
VIOLATION_DISH_NOT_PERMITTED = "dish_not_permitted"
VIOLATION_DISH_NOT_VEGETARIAN = "dish_not_vegetarian"
VIOLATION_DISH_NOT_JAIN_FRIENDLY = "dish_not_jain_friendly"

# Allergen protection (M5.2). -------------------------------------------------
# The canonical allergen vocabulary used by the dataset's ``Dish.allergens``
# values; user-declared allergens are normalized onto it before comparison.
CANONICAL_ALLERGENS = frozenset(
    {"dairy", "gluten", "soy", "peanut", "tree_nut", "egg", "shellfish"}
)

# Alias keys are compared after trimming, casefolding and collapsing spaces,
# hyphens and underscores into single underscores. Rationale per entry:
# - plurals/colloquial forms of canonical values ("peanuts", "eggs",
#   "tree nuts", "nuts" meaning tree nuts, "prawns"/"shrimp" for shellfish);
# - ingredient names for the allergen source ("milk"/"milk products" carry
#   dairy; "wheat" is the gluten-bearing grain in this vocabulary;
#   "groundnut(s)" is another name for peanut; "soya" for soy).
_ALLERGEN_ALIASES = {
    "peanuts": "peanut",
    "groundnut": "peanut",
    "groundnuts": "peanut",
    "ground_nut": "peanut",
    "ground_nuts": "peanut",
    "tree_nuts": "tree_nut",
    "nuts": "tree_nut",
    "milk": "dairy",
    "milk_products": "dairy",
    "wheat": "gluten",
    "soya": "soy",
    "eggs": "egg",
    "prawns": "shellfish",
    "shrimp": "shellfish",
}

# Stable allergen violation codes.
VIOLATION_ALLERGEN_CONFLICT = "allergen_conflict"
VIOLATION_ALLERGEN_STATUS_UNKNOWN = "allergen_status_unknown"
VIOLATION_ALLERGEN_INFO_UNKNOWN = "allergen_info_unknown"


def normalize_allergen(value: str) -> str:
    """Return the canonical form of ``value``.

    Trims, casefolds, collapses internal whitespace and treats spaces, hyphens
    and underscores as equivalent separators. Known aliases map to canonical
    values. Unrecognized values are returned in their cleaned, underscored form
    so they are never silently discarded nor treated as safe.
    """
    if not isinstance(value, str):
        raise TypeError("Allergen values must be strings.")
    cleaned = " ".join(
        value.strip().casefold().replace("-", " ").replace("_", " ").split()
    )
    if not cleaned:
        return ""
    key = cleaned.replace(" ", "_")
    if key in CANONICAL_ALLERGENS:
        return key
    return _ALLERGEN_ALIASES.get(key, key)


def is_known_allergen(value: str) -> bool:
    """Return whether ``value`` normalizes onto a canonical allergen."""
    return normalize_allergen(value) in CANONICAL_ALLERGENS


class GuardrailViolation(ValueError):
    """Base class for guardrail rejections with a stable machine-readable code."""

    code = "guardrail_violation"

    def __init__(self, message: str | None = None) -> None:
        super().__init__(
            message or "Dish is not compatible with your dietary profile."
        )


class ProfileRequiredError(GuardrailViolation):
    """Raised when a user has no dietary profile to validate against."""

    code = "profile_required"

    def __init__(self, message: str | None = None) -> None:
        super().__init__(message or "A dietary profile is required before ordering.")


class DietRestrictionError(GuardrailViolation):
    """Raised when a dish violates the user's dietary profile."""

    code = "diet_restriction"

    def __init__(
        self,
        message: str | None = None,
        *,
        violations: tuple[str, ...] = (),
    ) -> None:
        super().__init__(
            message or "Dish is not compatible with your dietary preference."
        )
        self.violations = tuple(violations)


class AllergenRestrictionError(GuardrailViolation):
    """Raised when a dish contains an allergen declared in the user's profile."""

    code = "allergen_conflict"

    def __init__(self, message: str | None = None) -> None:
        super().__init__(
            message or "This dish contains an allergen in your profile."
        )


class AllergenStatusUnknownError(GuardrailViolation):
    """Raised when a declared user allergen cannot be normalized confidently.

    An unrecognized user restriction can never be verified as absent from a
    dish, so operations fail closed rather than silently dropping it.
    """

    code = "allergen_status_unknown"

    def __init__(self, message: str | None = None) -> None:
        super().__init__(
            message
            or "One of your declared allergens is unrecognized, so dishes "
            "cannot be verified as safe for you."
        )


class AllergenInfoUnknownError(GuardrailViolation):
    """Raised when a dish's allergen metadata is missing, empty or unreliable.

    Missing allergen metadata is never treated as proof that a dish is
    allergen-free; for users with declared allergens the dish is rejected.
    """

    code = "allergen_info_unknown"

    def __init__(self, message: str | None = None) -> None:
        super().__init__(
            message
            or "We cannot verify allergen information for this dish, so it "
            "cannot be added to your cart."
        )


def load_user_profile(session: Session, user_id: UUID) -> UserProfile | None:
    """Return the user's dietary profile, or ``None`` when it is missing."""
    return session.scalar(
        select(UserProfile).where(UserProfile.user_id == user_id)
    )


def _dish_metadata_violations(dish: Dish) -> list[str]:
    """Reject missing, unknown or self-contradictory dish classification metadata."""
    veg_type = dish.veg_type
    if not isinstance(veg_type, str) or veg_type not in KNOWN_VEG_TYPES:
        return [VIOLATION_DISH_CLASSIFICATION_UNKNOWN]
    if dish.is_vegetarian is None or dish.jain_friendly is None:
        return [VIOLATION_DISH_CLASSIFICATION_UNKNOWN]

    violations: list[str] = []
    if veg_type == "veg" and dish.is_vegetarian is not True:
        violations.append(VIOLATION_DISH_METADATA_INCONSISTENT)
    if veg_type != "veg" and dish.is_vegetarian is True:
        violations.append(VIOLATION_DISH_METADATA_INCONSISTENT)
    if veg_type != "veg" and dish.jain_friendly is True:
        violations.append(VIOLATION_DISH_METADATA_INCONSISTENT)
    return violations


def diet_violations(dish: Dish, profile: UserProfile) -> list[str]:
    """Return stable violation codes for ``dish`` against ``profile``'s diet.

    An empty list means the dish is permitted for the user's dietary profile.
    """
    if profile is None:
        return [VIOLATION_PROFILE_REQUIRED]
    try:
        diet_type = DietType(profile.diet_type)
    except (TypeError, ValueError):
        return [VIOLATION_DIET_TYPE_UNKNOWN]

    metadata_violations = _dish_metadata_violations(dish)
    if metadata_violations:
        return metadata_violations

    violations: list[str] = []
    if dish.veg_type not in ALLOWED_VEG_TYPES_BY_DIET[diet_type]:
        violations.append(VIOLATION_DISH_NOT_PERMITTED)
    if diet_type in VEGETARIAN_DIETS and dish.is_vegetarian is not True:
        violations.append(VIOLATION_DISH_NOT_VEGETARIAN)
    if diet_type is DietType.JAIN and dish.jain_friendly is not True:
        violations.append(VIOLATION_DISH_NOT_JAIN_FRIENDLY)
    return violations


def allergen_violations(dish: Dish, profile: UserProfile | None) -> list[str]:
    """Return stable violation codes for ``dish`` against ``profile``'s allergens.

    An empty list means no allergen-based rejection applies. Users without
    declared allergens are never rejected on allergen grounds, whatever the
    dish metadata looks like. For users with declared allergens, missing,
    empty, malformed or unrecognized dish metadata fails closed: an empty
    allergen array is unknown information, never proof of safety. Metadata is
    the only comparison basis; dish names and descriptions are never used.
    """
    if profile is None:
        return [VIOLATION_PROFILE_REQUIRED]

    declared = profile.allergens
    if declared is None or not isinstance(declared, (list, tuple, set)):
        return [VIOLATION_ALLERGEN_STATUS_UNKNOWN]
    if any(not isinstance(value, str) or not value.strip() for value in declared):
        return [VIOLATION_ALLERGEN_STATUS_UNKNOWN]
    if not declared:
        # No declared allergens: metadata gaps create no allergen rejection.
        return []

    normalized_declared = {normalize_allergen(value) for value in declared}
    if not normalized_declared <= CANONICAL_ALLERGENS:
        # An unrecognized declared allergen can never be verified as absent.
        return [VIOLATION_ALLERGEN_STATUS_UNKNOWN]

    metadata = dish.allergens
    if metadata is None or not isinstance(metadata, (list, tuple, set)):
        return [VIOLATION_ALLERGEN_INFO_UNKNOWN]
    if any(not isinstance(value, str) or not value.strip() for value in metadata):
        return [VIOLATION_ALLERGEN_INFO_UNKNOWN]
    if not metadata:
        # Empty metadata is unknown, never proof of being allergen-free.
        return [VIOLATION_ALLERGEN_INFO_UNKNOWN]

    normalized_metadata = {normalize_allergen(value) for value in metadata}
    if not normalized_metadata <= CANONICAL_ALLERGENS:
        # Metadata contains values outside the known vocabulary, so the
        # dish's allergen safety cannot be reliably established.
        return [VIOLATION_ALLERGEN_INFO_UNKNOWN]

    if normalized_declared & normalized_metadata:
        return [VIOLATION_ALLERGEN_CONFLICT]
    return []


def assert_dish_orderable(dish: Dish, profile: UserProfile | None) -> None:
    """Raise a typed guardrail error when ``dish`` is not orderable for ``profile``.

    Dietary restrictions (M5.1) are checked first, then allergen restrictions
    (M5.2). Missing profiles, unrecognized user allergens and unknown or
    contradictory dish metadata all fail closed.
    """
    if profile is None:
        raise ProfileRequiredError()
    diet_codes = diet_violations(dish, profile)
    if diet_codes:
        raise DietRestrictionError(violations=tuple(diet_codes))
    allergen_codes = allergen_violations(dish, profile)
    if allergen_codes:
        code = allergen_codes[0]
        if code == VIOLATION_ALLERGEN_CONFLICT:
            raise AllergenRestrictionError()
        if code == VIOLATION_ALLERGEN_STATUS_UNKNOWN:
            raise AllergenStatusUnknownError()
        if code == VIOLATION_ALLERGEN_INFO_UNKNOWN:
            raise AllergenInfoUnknownError()
        raise DietRestrictionError(violations=tuple(allergen_codes))
