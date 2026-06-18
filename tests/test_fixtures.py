from worldcup.fixtures import find_fixture, load_fixtures


def test_fixtures_load():
    fixtures = load_fixtures()
    assert len(fixtures) > 50


def test_find_fixture_is_order_independent():
    forward = find_fixture("Mexico", "South Africa")
    reverse = find_fixture("South Africa", "Mexico")
    assert forward is not None
    assert forward == reverse
    assert forward.group == "Group A"
    assert forward.stadium


def test_find_fixture_resolves_aliases():
    # "USA" deve casar com o jogo "USA v Paraguay" incluído na tabela.
    assert find_fixture("United States", "Paraguay") is not None


def test_unknown_pair_returns_none():
    assert find_fixture("Narnia", "Atlantis") is None
