"""The gate in CI: the card, trained again from the raw source, must still be as good on the loans of 2015."""

from __future__ import annotations

from .config import VALIDATION
from .models import inputs, make
from .tune import between, by_quarter, known, settings


def check(d, floor: float) -> bool:
    past, new = known(d, VALIDATION[0]), between(d, *VALIDATION)
    card = make("card", settings()).fit(inputs(past), past["bad"].to_numpy())
    got = by_quarter(new, card.predict(inputs(new)))
    print(f"AUC of the card on the loans of {VALIDATION[0].year}: {got:.4f}, floor {floor}")
    return got >= floor
