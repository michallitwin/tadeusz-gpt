from tadeusz.beniowski import load_cantos, load_splits, remove_markers, replace_unknown, split_cantos
from tadeusz.data import build_vocab, load_text


def test_split_cantos_removes_header_and_footer():
    raw = "Title\n\nPieśń I\none\nPieśń II\ntwo\n-----\nLicense"
    assert split_cantos(raw) == {"I": "\none\n", "II": "\ntwo\n"}


def test_remove_markers_keeps_verses_and_their_indent():
    assert remove_markers("\nIV\n\n  I kraj był cały…\n…………..\n\n\nWięc") == "  I kraj był cały…\n\nWięc"


def test_replace_unknown_counts_what_it_changed():
    text, counts = replace_unknown("„Bat'ku”")
    assert text == "«Batku»"
    assert (counts["„"], counts["'"], counts["”"], counts["ö"]) == (1, 1, 1, 0)


def test_the_model_knows_every_character():
    known = build_vocab(load_text())[0]
    assert set("".join(load_cantos().values())) <= set(known)


def test_every_canto_is_in_exactly_one_split():
    cantos, splits = load_cantos(), load_splits()
    assert len(cantos) == 14
    for text in cantos.values():
        assert sum(text in split for split in splits.values()) == 1


def test_no_verse_is_shared_between_splits():
    verses = [{v.strip() for v in s.splitlines() if len(v.strip()) > 15} for s in load_splits().values()]
    train, val, test = verses
    assert not (train & val or train & test or val & test)
