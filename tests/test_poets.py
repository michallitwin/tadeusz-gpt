import xml.etree.ElementTree as ET
from collections import defaultdict

from tadeusz.poets import (
    LEFT_OUT,
    MAX_PER_WORK,
    MIN_CHARS,
    POETS,
    SHARES,
    assign_splits,
    clean_stanza,
    cut_passages,
    drop_repeats,
    even_out,
    find_names,
    hide_names,
    load_passages,
    long_verses,
    pick_evenly,
    read_poem,
    read_text,
    top_work,
)


def test_read_text_skips_footnotes_and_themes_but_keeps_the_verse_after_them():
    stanza = ET.fromstring("<strofa><motyw>Las</motyw>Szumi <pe>footnote</pe>las,/\nszumi</strofa>")
    assert read_text(stanza) == "Szumi las,/\nszumi"


def test_clean_stanza_makes_one_line_per_verse():
    assert clean_stanza('  ,,Litwo"  ---/\n ojczyzno\nmoja/\n') == "„Litwo” —\nojczyzno moja"


def test_read_poem_leaves_out_titles_and_works_in_prose():
    verse = "<strofa>Jeden/\ndwa</strofa>"
    assert read_poem(f"<utwor><nazwa_utworu>Title</nazwa_utworu>{verse}</utwor>") == "Jeden\ndwa"
    assert read_poem(f"<utwor>{verse}<akap>A much longer piece of prose.</akap></utwor>") == ""


def test_drop_repeats_keeps_the_longer_copy():
    verses = [f"A long enough verse, number {i}" for i in range(5)]
    long = {"poet": "Asnyk", "text": "\n".join(verses)}
    short = {"poet": "Asnyk", "text": "\n".join(verses[:3])}
    other_poet = {"poet": "Norwid", "text": "\n".join(verses[:3])}
    assert drop_repeats([short, long, other_poet]) == [long, other_poet]


def test_top_work_climbs_to_the_whole_volume():
    books = {"poem": {"parent": {"slug": "cycle"}}, "cycle": {"parent": {"slug": "volume"}}, "volume": {}}
    assert top_work("poem", books) == "volume"


def test_even_out_hides_the_edition():
    assert even_out("«téj» „tej” –\n— a potem") == '"Tej" "tej" —\n— A potem'


def test_hide_names_finds_heroes_but_not_the_first_word_of_a_verse():
    texts = ["Wtem do izby wszedł Pimpuś", "Pimpuś skoczył", "Nagle wszedł Pan, a pan"]
    names = find_names(texts)
    assert names == {"Pimpuś"}
    assert hide_names(texts[1], names) == "X skoczył"


def test_cut_passages_keeps_every_verse_and_joins_a_short_ending():
    poem = "\n".join(f"verse number {i:03}" for i in range(60))  # 1,019 characters
    passages = cut_passages(poem)
    assert "\n".join(passages) == poem
    assert all(len(p) >= MIN_CHARS for p in passages)
    assert cut_passages("too short") == []


def test_pick_evenly_covers_the_whole_list():
    assert pick_evenly(list("abcdefgh"), 4) == list("aceg")


def test_assign_splits_gives_the_largest_work_to_training():
    splits = assign_splits({"big": 70, "b": 15, "c": 15})
    assert splits == {"big": "train", "b": "val", "c": "test"}


def test_no_work_is_in_more_than_one_split():
    splits = defaultdict(set)
    for p in load_passages():
        splits[p["poet"], p["work"]].add(p["split"])
    assert all(len(s) == 1 for s in splits.values())
    assert not {work for _, work in splits} & LEFT_OUT


def test_every_poet_is_in_every_split_and_no_work_is_over_the_limit():
    passages = load_passages()
    assert {(p["poet"], p["split"]) for p in passages} == {(poet, s) for poet in POETS for s in SHARES}
    per_work = defaultdict(int)
    for p in passages:
        per_work[p["poet"], p["work"]] += 1
    assert max(per_work.values()) <= MAX_PER_WORK


def test_no_long_verse_is_shared_between_splits():
    verses = defaultdict(set)
    for p in load_passages():
        verses[p["split"]] |= long_verses(p["text"])
    assert not verses["train"] & verses["val"]
    assert not verses["train"] & verses["test"]
    assert not verses["val"] & verses["test"]
