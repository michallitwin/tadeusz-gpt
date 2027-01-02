import pytest
from streamlit.testing.v1 import AppTest

from tadeusz.data import ROOT
from tadeusz.poets import POETS


@pytest.fixture
def app():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    return app


def write(app, prompt, poet=0):
    app.text_input[0].set_value(prompt)
    app.selectbox[2].select_index(poet)
    app.button[1].click().run()
    assert not app.exception
    return app


@pytest.mark.parametrize("poet", [0, 1])
def test_both_poets_write_and_the_text_is_marked_as_generated(app, poet):
    before = len(app.markdown)
    write(app, "Litwo", poet)
    assert len(app.markdown) == before + 1
    assert "<b>Litwo</b>" in app.markdown[-1].value
    assert "\n" not in app.markdown[-1].value  # an empty line would break the page
    assert "Generated text" in app.caption[-1].value


def test_unknown_characters_are_skipped_and_reported(app):
    write(app, "Hej 🙂 <b>7</b>")
    assert "🙂" in app.info[0].value
    assert "<b>Hej  b/b</b>" in app.markdown[-1].value


def test_a_prompt_with_nothing_to_read_gives_a_warning(app):
    write(app, "777")
    assert len(app.warning) == 1


def test_the_classifier_shows_its_guess_for_the_example(app):
    app.button[0].click().run()
    assert not app.exception
    assert app.subheader[-1].value in POETS


def test_a_short_poem_gives_a_warning(app):
    app.text_area[0].set_value("Litwo! Ojczyzno moja!")
    app.button[0].click().run()
    assert not app.exception
    assert len(app.warning) == 1


def test_changing_the_opening_line_changes_the_saved_texts(app):
    first = app.markdown[2].value
    app.selectbox[1].select_index(3).run()
    assert app.markdown[2].value != first


@pytest.mark.parametrize("model", [1, 2])
def test_every_pretrained_model_has_its_own_texts(app, model):
    first = app.markdown[3].value
    app.selectbox[0].select_index(model).run()
    assert not app.exception
    assert app.markdown[3].value != first
