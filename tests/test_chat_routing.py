from unittest.mock import Mock

import pytest

from sparkdocs.service import needs_document

PRIOR_DOCUMENT_TURN = ("DOCUMENT: When is the outdoor claim due?",)


@pytest.mark.parametrize(
    "message",
    ["Got it!", "Much appreciated.", "Goodbye", "  Makes   sense!  ", "Thanks for your help!"],
)
def test_social_turn_skips_provider_routing(message: str) -> None:
    provider = Mock()

    assert not needs_document(provider, message, PRIOR_DOCUMENT_TURN)
    provider.generate.assert_not_called()


@pytest.mark.parametrize(
    ("message", "route", "use_document"),
    [
        ("Thanks, what about indoor claims?", "DOCUMENT", True),
        ("Show me where it says that.", "DOCUMENT", True),
        ("I appreciate how clearly you explained that.", "general.", False),
        ("Thanks! What is the capital of France?", "GENERAL", False),
    ],
)
def test_router_classifies_actual_request(message: str, route: str, use_document: bool) -> None:
    provider = Mock()
    provider.generate.return_value = route

    assert needs_document(provider, message, PRIOR_DOCUMENT_TURN) is use_document
    prompt = provider.generate.call_args.args[0]
    assert message in prompt and PRIOR_DOCUMENT_TURN[0] in prompt


@pytest.mark.parametrize("route", ["CLARIFY", "I would need more information."])
def test_unclear_route_requires_clarification(route: str) -> None:
    provider = Mock()
    provider.generate.return_value = route

    assert needs_document(provider, "What about that?", PRIOR_DOCUMENT_TURN) is None
