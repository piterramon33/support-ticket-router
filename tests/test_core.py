import json
import random

from ticket_router.data import clean, sample_per_class, split_val
from ticket_router.evaluate import score, wilson
from ticket_router.prompts import parse_output, prompted_system, target_json
from ticket_router.taxonomy import INTENT_TO_QUEUE, INTENTS, QUEUES, normalize_intent


def test_taxonomy_has_77_intents_each_in_one_queue():
    assert len(INTENTS) == 77
    assert sum(len(v) for v in QUEUES.values()) == 77


def test_normalize_irregular_label_names():
    assert normalize_intent("Refund_not_showing_up") in INTENT_TO_QUEUE
    assert normalize_intent("reverted_card_payment?") in INTENT_TO_QUEUE


def test_target_round_trips_through_parser():
    parsed = parse_output(target_json("card_arrival"))
    assert parsed == {"queue": "card_services", "intent": "card_arrival", "valid_json": True}


def test_parser_handles_noise_and_garbage():
    noisy = 'Sure! {"queue": "Transfers", "intent": " Cancel_Transfer "} hope it helps'
    assert parse_output(noisy)["intent"] == "cancel_transfer"
    assert parse_output("no json here")["valid_json"] is False
    assert parse_output('{"queue": "x"}')["valid_json"] is False
    assert parse_output('{"queue": "x", "intent": ')["intent"] == ""


def test_clean_drops_duplicates_across_splits():
    seen = set()
    train, _ = clean([{"text": "Where is my card?", "intent": "card_arrival"}], seen)
    test, dropped = clean(
        [{"text": "where is  my card", "intent": "card_arrival"}, {"text": "new one", "intent": "atm_support"}], seen
    )
    assert len(train) == 1 and [r["text"] for r in test] == ["new one"]
    assert dropped["duplicate"] == 1


def _rows(per_intent=8):
    return [
        {"text": f"{i} {n}", "intent": i, "queue": INTENT_TO_QUEUE[i]}
        for i in INTENTS[:5]
        for n in range(per_intent)
    ]


def test_val_split_is_disjoint_and_stratified():
    train, val = split_val(_rows(), 2, random.Random(0))
    assert len(val) == 10 and len(train) == 30
    assert not {r["text"] for r in train} & {r["text"] for r in val}


def test_per_class_subsets_are_nested():
    rows = _rows()
    random.Random(1).shuffle(rows)
    small, big = sample_per_class(rows, 2), sample_per_class(rows, 4)
    assert len(small) == 10 and len(big) == 20
    assert {r["text"] for r in small} <= {r["text"] for r in big}
    assert sample_per_class(rows, None) == rows


def test_score_and_wilson():
    rows = [{"intent": "card_arrival", "queue": "card_services"}] * 4
    preds = [{"intent": "card_arrival", "queue": "card_services", "valid_json": True}] * 3 + [
        {"intent": "made_up", "queue": "", "valid_json": False}
    ]
    m = score(rows, preds)
    assert m["intent_accuracy"] == 0.75 and m["valid_json"] == 0.75 and m["intent_in_taxonomy"] == 0.75
    lo, hi = wilson(75, 100)
    assert 0.65 < lo < 0.75 < hi < 0.83


def test_prompted_system_lists_every_intent():
    system = prompted_system([{"text": "hi", "intent": "atm_support"}])
    assert all(i in system for i in INTENTS)
    assert json.loads(system.strip().splitlines()[-1])["intent"] == "atm_support"
