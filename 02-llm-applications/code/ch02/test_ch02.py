"""Run from the code/ folder:  python -m pytest ch02 -q"""

import pytest

from ch02.client import ask
from ch02.cost import Price, cost_usd
from ch02.helpline import SYSTEM, scripted_helpline
from ch02.sim import AuthenticationError, CappedModel, FlakyModel, OverloadedError, RateLimitError
from common import Reply, assistant, user


def test_system_prompt_changes_the_answer():
    model = scripted_helpline()
    question = [user("How long does standard shipping take?")]
    assert "5-7" in model.chat(question).text
    assert "3-5 business days" in model.chat(question, system=SYSTEM).text


def test_follow_up_needs_the_history():
    model = scripted_helpline()
    alone = model.chat([user("And express?")], system=SYSTEM)
    first = model.chat([user("How long does standard shipping take?")], system=SYSTEM)
    with_history = model.chat(
        [user("How long does standard shipping take?"), assistant(first), user("And express?")], system=SYSTEM
    )
    assert "1-2 business days" not in alone.text
    assert "1-2 business days" in with_history.text
    assert with_history.input_tokens > alone.input_tokens


def test_capped_model_reports_max_tokens():
    reply = CappedModel(scripted_helpline()).chat([user("What is your return policy?")], system=SYSTEM, max_tokens=30)
    assert reply.stop_reason == "max_tokens"
    assert reply.output_tokens == 30


def test_cost_from_usage():
    reply = Reply(input_tokens=1_000, output_tokens=200, cached_tokens=10_000)
    price = Price(input=4.00, output=20.00, cached_input=0.20)
    assert cost_usd(reply, price) == pytest.approx(0.004 + 0.004 + 0.002)


def test_ask_retries_retryable_errors_and_honours_retry_after():
    waits: list[float] = []
    flaky = FlakyModel(scripted_helpline(), failures=[RateLimitError("slow down", retry_after=3), OverloadedError("busy")])
    answer = ask(flaky, "How long does standard shipping take?", system=SYSTEM, sleep=waits.append)
    assert answer.attempts == 3
    assert waits == [3, 2]


def test_ask_gives_up_after_max_attempts():
    flaky = FlakyModel(scripted_helpline(), failures=[OverloadedError("busy")] * 3)
    with pytest.raises(OverloadedError):
        ask(flaky, "How long does standard shipping take?", sleep=lambda seconds: None)
    assert flaky.attempts == 3


def test_ask_does_not_retry_authentication_errors():
    flaky = FlakyModel(scripted_helpline(), failures=[AuthenticationError("bad key")])
    with pytest.raises(AuthenticationError):
        ask(flaky, "How long does standard shipping take?", sleep=lambda seconds: None)
    assert flaky.attempts == 1


def test_ask_flags_truncated_answers():
    answer = ask(CappedModel(scripted_helpline()), "What is your return policy?", system=SYSTEM, max_tokens=30)
    assert answer.complete is False
