"""Support queues for the 77 Banking77 intents.

Banking77 only labels the intent. The queue is the team a ticket would be sent to;
it is assigned here by hand, one queue per intent, so it is a deterministic function
of the intent and not an independent annotation.
"""

QUEUES: dict[str, list[str]] = {
    "card_services": [
        "activate_my_card", "card_about_to_expire", "card_acceptance", "card_arrival",
        "card_delivery_estimate", "card_linking", "card_not_working", "change_pin",
        "contactless_not_working", "disposable_card_limits", "get_disposable_virtual_card",
        "get_physical_card", "getting_spare_card", "getting_virtual_card",
        "order_physical_card", "pin_blocked", "virtual_card_not_working",
        "visa_or_mastercard", "apple_pay_or_google_pay", "supported_cards_and_currencies",
    ],
    "card_payments": [
        "card_payment_fee_charged", "card_payment_not_recognised",
        "card_payment_wrong_exchange_rate", "declined_card_payment",
        "pending_card_payment", "reverted_card_payment", "transaction_charged_twice",
        "extra_charge_on_statement", "direct_debit_payment_not_recognised",
        "refund_not_showing_up", "request_refund",
    ],
    "cash_and_atm": [
        "atm_support", "card_swallowed", "cash_withdrawal_charge",
        "cash_withdrawal_not_recognised", "declined_cash_withdrawal",
        "pending_cash_withdrawal", "wrong_amount_of_cash_received",
        "wrong_exchange_rate_for_cash_withdrawal",
    ],
    "transfers": [
        "balance_not_updated_after_bank_transfer", "beneficiary_not_allowed",
        "cancel_transfer", "declined_transfer", "failed_transfer", "pending_transfer",
        "receiving_money", "transfer_fee_charged", "transfer_into_account",
        "transfer_not_received_by_recipient", "transfer_timing",
    ],
    "top_ups": [
        "automatic_top_up", "balance_not_updated_after_cheque_or_cash_deposit",
        "pending_top_up", "top_up_by_bank_transfer_charge", "top_up_by_card_charge",
        "top_up_by_cash_or_cheque", "top_up_failed", "top_up_limits", "top_up_reverted",
        "topping_up_by_card", "verify_top_up",
    ],
    "currency_exchange": [
        "exchange_charge", "exchange_rate", "exchange_via_app", "fiat_currency_support",
    ],
    "security_and_fraud": [
        "compromised_card", "lost_or_stolen_card", "lost_or_stolen_phone",
        "passcode_forgotten",
    ],
    "identity_and_account": [
        "age_limit", "country_support", "edit_personal_details", "terminate_account",
        "unable_to_verify_identity", "verify_my_identity", "verify_source_of_funds",
        "why_verify_identity",
    ],
}

INTENT_TO_QUEUE: dict[str, str] = {i: q for q, intents in QUEUES.items() for i in intents}
INTENTS: list[str] = sorted(INTENT_TO_QUEUE)


def normalize_intent(name: str) -> str:
    """Banking77 has two irregular label names ('Refund_not_showing_up', 'reverted_card_payment?')."""
    return name.strip().lower().rstrip("?").replace(" ", "_")
